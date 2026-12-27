#!/usr/bin/env python
"""Train the DINO-WM predictor from cached frozen-encoder features.

Everything except where obs["visual"] comes from is upstream:
  - config composed from upstream conf/ (train.yaml + env=pusht), no hand-copied hparams
  - slices from upstream load_pusht_slice_train_val after utils.seed(training.seed)
    -> the same fixed slice order upstream's Trainer iterates (shuffle=False, every epoch)
  - modules/loss: upstream VWorldModel + ViTPredictor + ProprioceptiveEmbedding
  - optimizers: as Trainer.init_optimizers (AdamW predictor; AdamW action+proprio)
Deliberate differences: decoder not trained (has_decoder=False; it is visualization-only and
its loss never reaches the predictor, z is detached), single GPU, features from cache (fp16).

Output is an upstream-format run dir that plan.py loads unchanged:
  <out-base>/outputs/<run>/hydra.yaml, checkpoints/model_{latest,<epoch>}.pth
plus train_state.pt (exact resume, incl. mid-epoch) and train_log.jsonl.

  CUDA_VISIBLE_DEVICES=0 python scripts/train_predictor.py --run m2_smoke --n-rollout 512 --max-steps 3000
"""
import argparse
import hashlib
import itertools
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import paths  # noqa: E402
from harness import encoders as enc_registry  # noqa: E402
from harness import projection as projmod  # noqa: E402
from harness.cached import CachedFeatureEncoder, CachedSlices  # noqa: E402
from harness.feature_store import FeatureStore  # noqa: E402

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name -> <out-base>/outputs/<run>")
    ap.add_argument("--encoder", default="dinov2_vits14")
    ap.add_argument("--env", default="pusht")
    ap.add_argument("--dataset", default="pusht_noise")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=None, help="stop (and export) after this many total steps")
    ap.add_argument("--n-rollout", type=int, default=None, help="use only the first N train episodes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--micro-batch", type=int, default=16,
                    help="gradient-accumulation chunk; effective batch stays training.batch_size (32). "
                         "Upstream's dense 588-token attention at 32 needs ~12 GB of activations.")
    ap.add_argument("--projection", default="auto",
                    help="fixed projection to --common-dim: auto | identity | pca | pca_rms-<ref_encoder_id>. "
                         "auto = identity if D == common-dim else pca_rms-dinov2_vits14 (harness/projection.py)")
    ap.add_argument("--common-dim", type=int, default=384)
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="fp32",
                    help="bf16 = torch.autocast(bfloat16) for the training forward (fp32 master weights, "
                         "fp32 optimizer, loss in fp32). Validation is always fp32.")
    ap.add_argument("--attn", choices=["upstream", "sdpa"], default="upstream",
                    help="sdpa: fused attention, same math (harness/fast_attention.py, test_fast_attention.py)")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--save-every", type=int, default=5000, help="resume-state cadence (steps)")
    ap.add_argument("--out-base", default=str(paths.CKPT_BASE))
    ap.add_argument("overrides", nargs="*", help="extra hydra overrides for upstream conf/train.yaml")
    return ap.parse_args()


def compose_cfg(args):
    ov = [f"env={args.env}", "has_decoder=False", "model.train_decoder=False",
          f"training.seed={args.seed}", f"training.epochs={args.epochs}",
          f"env.dataset.n_rollout={'null' if args.n_rollout is None else args.n_rollout}"] + args.overrides
    with initialize_config_dir(config_dir=str(paths.UPSTREAM / "conf"), version_base=None):
        cfg = compose("train", overrides=ov)
    return cfg, ov


def resolve_projection(args, store_tr, cache_dir):
    """-> (Projection or None, projection_id). None means identity (no op, exact reproduction path)."""
    method = args.projection
    if method == "auto":
        method = "identity" if store_tr.D == args.common_dim else "pca_rms-dinov2_vits14"
    if method == "identity":
        assert store_tr.D == args.common_dim, (store_tr.D, args.common_dim)
        return None, f"identity{args.common_dim}"
    base, _, ref = method.partition("_rms-")
    pid = projmod.projection_id(base, args.common_dim, ref or None)
    path = cache_dir / "projections" / f"{pid}.npz"
    if not path.exists():
        target = None
        if ref:
            target = projmod.feature_rms(FeatureStore(paths.CACHE_ROOT / ref / args.dataset / "train"))
        projmod.fit(store_tr, path, base, args.common_dim, target_rms=target, rms_ref=ref or None)
    return projmod.Projection.load(path), pid


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def set_rng_state(s):
    random.setstate(s["python"]); np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"]); torch.cuda.set_rng_state_all(s["cuda"])


def to_device(obs, act, device):
    return {k: v.to(device, non_blocking=True) for k, v in obs.items()}, act.to(device, non_blocking=True)


def main():
    args = parse()
    paths.require_pinned_gpu()
    from utils import seed as upstream_seed

    if args.attn == "sdpa":
        from harness import fast_attention
        fast_attention.enable()
    cfg, overrides = compose_cfg(args)
    run_dir = Path(args.out_base) / "outputs" / args.run
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    log_f = open(run_dir / "train_log.jsonl", "a")

    def log(rec):
        rec = {"time": datetime.now().isoformat(timespec="seconds"), **rec}
        log_f.write(json.dumps(rec) + "\n"); log_f.flush()
        print(json.dumps(rec), flush=True)

    # ---- data: upstream slicer (same seed -> same slice permutation), visual from cache
    upstream_seed(cfg.training.seed)
    slicers, _ = hydra.utils.call(cfg.env.dataset, num_hist=cfg.num_hist, num_pred=cfg.num_pred,
                                  frameskip=cfg.frameskip)
    cache_dir = paths.CACHE_ROOT / args.encoder / args.dataset
    store_tr, store_va = FeatureStore(cache_dir / "train"), FeatureStore(cache_dir / "val")
    train_ds, val_ds = CachedSlices(slicers["train"], store_tr), CachedSlices(slicers["valid"], store_va)
    P = store_tr.P
    proj, proj_id = resolve_projection(args, store_tr, cache_dir)
    D = store_tr.D if proj is None else proj.d_out

    # ---- model: upstream modules, built as Trainer.init_models builds them
    device = torch.device("cuda:0")
    encoder = CachedFeatureEncoder(emb_dim=store_tr.D, source_encoder_id=args.encoder,
                                   projection=None if proj is None else proj.to(device))
    proprio_encoder = hydra.utils.instantiate(cfg.proprio_encoder, in_chans=slicers["train"].proprio_dim,
                                              emb_dim=cfg.proprio_emb_dim)
    action_encoder = hydra.utils.instantiate(cfg.action_encoder, in_chans=slicers["train"].action_dim,
                                             emb_dim=cfg.action_emb_dim)
    num_patches = (cfg.img_size // 16) ** 2
    assert num_patches == P, f"predictor expects {num_patches} patches, cache has {P}"
    predictor = hydra.utils.instantiate(
        cfg.predictor, num_patches=num_patches, num_frames=cfg.num_hist,
        dim=D + (proprio_encoder.emb_dim * cfg.num_proprio_repeat
                 + action_encoder.emb_dim * cfg.num_action_repeat) * cfg.concat_dim)
    model = hydra.utils.instantiate(
        cfg.model, encoder=encoder, proprio_encoder=proprio_encoder, action_encoder=action_encoder,
        predictor=predictor, decoder=None, proprio_dim=proprio_encoder.emb_dim,
        action_dim=action_encoder.emb_dim, concat_dim=cfg.concat_dim,
        num_action_repeat=cfg.num_action_repeat, num_proprio_repeat=cfg.num_proprio_repeat).to(device)
    opt_pred = torch.optim.AdamW(predictor.parameters(), lr=cfg.training.predictor_lr)
    opt_act = torch.optim.AdamW(itertools.chain(action_encoder.parameters(), proprio_encoder.parameters()),
                                lr=cfg.training.action_encoder_lr)
    n_params = sum(p.numel() for m in (predictor, action_encoder, proprio_encoder) for p in m.parameters())

    # ---- resume
    epoch, step_in_epoch, global_step = 1, 0, 0
    state_path = run_dir / "train_state.pt"
    if state_path.exists():
        st = torch.load(state_path, map_location=device)
        for name, m in (("predictor", predictor), ("action_encoder", action_encoder),
                        ("proprio_encoder", proprio_encoder)):
            m.load_state_dict(st[name])
        opt_pred.load_state_dict(st["opt_pred"]); opt_act.load_state_dict(st["opt_act"])
        epoch, step_in_epoch, global_step = st["epoch"], st["step_in_epoch"], st["global_step"]
        set_rng_state(st["rng"])
        log({"event": "resume", "epoch": epoch, "step_in_epoch": step_in_epoch, "global_step": global_step})

    # ---- hydra.yaml for plan.py (the real encoder config, not the cache stub)
    if not (run_dir / "hydra.yaml").exists():
        out_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        spec = enc_registry.get(args.encoder)
        if proj is None:
            enc_cfg = dict(spec.hydra_cfg)
        else:  # self-contained run dir: plan.py loads the projection copy that sits next to the ckpt
            import shutil
            shutil.copyfile(cache_dir / "projections" / f"{proj_id}.npz", run_dir / "projection.npz")
            enc_cfg = {"_target_": "harness.encoders.ProjectedEncoder", "base": dict(spec.hydra_cfg),
                       "projection_path": str(run_dir / "projection.npz")}
        with open_dict(out_cfg):
            out_cfg.encoder = enc_cfg
            out_cfg.saved_folder = str(run_dir)
            out_cfg.effective_batch_size = cfg.training.batch_size
            out_cfg.gpu_batch_size = cfg.training.batch_size
            me = Path(__file__).resolve()
            out_cfg.plannability = {
                "trained_from_cache": str(cache_dir), "encoder_id": args.encoder,
                "cache_meta": store_tr.meta.get("status"), "hydra_overrides": overrides,
                "attn_impl": args.attn, "micro_batch": args.micro_batch, "projection": proj_id,
                "precision": args.precision,
                "projection_meta": None if proj is None else proj.meta,
                "encoder_provenance": spec.provenance,
                "argv": sys.argv, "script_sha256": hashlib.sha256(me.read_bytes()).hexdigest(),
                "upstream_commit": paths.upstream_commit(), "created": datetime.now().isoformat(timespec="seconds")}
        (run_dir / "hydra.yaml").write_text(OmegaConf.to_yaml(out_cfg))

    bs = cfg.training.batch_size
    steps_per_epoch = -(-len(train_ds) // bs)
    log({"event": "start", "run_dir": str(run_dir), "train_slices": len(train_ds), "val_slices": len(val_ds),
         "train_episodes": len(slicers["train"].dataset), "steps_per_epoch": steps_per_epoch,
         "epochs": cfg.training.epochs, "max_steps": args.max_steps, "trainable_params": n_params,
         "P": P, "D_encoder": store_tr.D, "D": D, "projection": proj_id, "attn": args.attn, "precision": args.precision, "micro_batch": args.micro_batch,
         "gpu": torch.cuda.get_device_name(0)})

    def save_state():
        torch.save({"predictor": predictor.state_dict(), "action_encoder": action_encoder.state_dict(),
                    "proprio_encoder": proprio_encoder.state_dict(), "opt_pred": opt_pred.state_dict(),
                    "opt_act": opt_act.state_dict(), "epoch": epoch, "step_in_epoch": step_in_epoch,
                    "global_step": global_step, "rng": rng_state()}, str(state_path) + ".tmp")
        Path(str(state_path) + ".tmp").replace(state_path)

    def export(tag):
        # upstream Trainer.save_ckpt format (module objects); plan.py loads ALL_MODEL_KEYS + epoch
        ckpt = {"epoch": epoch, "predictor": predictor, "action_encoder": action_encoder,
                "proprio_encoder": proprio_encoder}
        torch.save(ckpt, run_dir / "checkpoints" / f"model_{tag}.pth")
        torch.save(ckpt, run_dir / "checkpoints" / "model_latest.pth")
        log({"event": "export", "tag": tag, "epoch": epoch, "global_step": global_step})

    @torch.no_grad()
    def validate():
        model.eval()
        tot, n = {}, 0
        loader = torch.utils.data.DataLoader(val_ds, batch_size=args.micro_batch, shuffle=False, num_workers=4)
        for obs, act, _ in loader:
            obs, act = to_device(obs, act, device)
            _, _, _, _, comps = model(obs, act)
            for k, v in comps.items():
                tot[k] = tot.get(k, 0.0) + v.item() * act.shape[0]
            n += act.shape[0]
        return {f"val_{k}": v / n for k, v in tot.items()}

    done = False
    while epoch <= cfg.training.epochs and not done:
        subset = torch.utils.data.Subset(train_ds, range(step_in_epoch * bs, len(train_ds)))
        loader = torch.utils.data.DataLoader(subset, batch_size=bs, shuffle=False, num_workers=args.num_workers,
                                             pin_memory=True, prefetch_factor=4 if args.num_workers else None)
        t_last, wait, agg, n_win = time.time(), 0.0, {}, 0  # n_win: steps in this log window
        t_fetch = time.time()
        for obs, act, _ in loader:
            wait += time.time() - t_fetch
            obs, act = to_device(obs, act, device)
            model.train()
            opt_pred.zero_grad(); opt_act.zero_grad()
            # Gradient accumulation over micro-batches: the upstream loss is an MSE mean, so the
            # size-weighted sum of micro-batch means == the full-batch mean (same effective batch).
            n = act.shape[0]
            comps = {}
            for s in range(0, n, args.micro_batch):
                sl = slice(s, s + args.micro_batch)
                w = act[sl].shape[0] / n
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                    _, _, _, loss, c = model({k: v[sl] for k, v in obs.items()}, act[sl])
                (loss * w).backward()
                for k, v in c.items():
                    comps[k] = comps.get(k, 0.0) + v.item() * w
            opt_pred.step(); opt_act.step()
            step_in_epoch += 1; global_step += 1
            for k, v in comps.items():
                agg[k] = agg.get(k, 0.0) + v
            n_win += 1
            if global_step % args.log_every == 0:
                dt = time.time() - t_last
                log({"step": global_step, "epoch": epoch, "step_in_epoch": step_in_epoch,
                     **{f"train_{k}": v / n_win for k, v in agg.items()},
                     "steps_per_s": n_win / dt, "data_wait_frac": wait / dt, "window_steps": n_win,
                     "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30})
                t_last, wait, agg, n_win = time.time(), 0.0, {}, 0
            if global_step % args.val_every == 0:
                log({"step": global_step, "epoch": epoch, **validate()})
            if global_step % args.save_every == 0:
                save_state()
            if args.max_steps is not None and global_step >= args.max_steps:
                done = True
                break
            t_fetch = time.time()
        if done:
            log({"step": global_step, "epoch": epoch, **validate()})
            save_state()
            export(f"step{global_step}")
            break
        log({"event": "epoch_end", "step": global_step, "epoch": epoch, **validate()})
        export(str(epoch))
        epoch, step_in_epoch = epoch + 1, 0
        save_state()
    log({"event": "done", "global_step": global_step, "epoch": epoch})


if __name__ == "__main__":
    main()

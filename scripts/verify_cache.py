#!/usr/bin/env python
"""Check cached features against the genuine upstream on-the-fly path:
PushTDataset.get_frames (CPU, default_transform) -> VWorldModel.encode_obs (GPU).
Upstream training calls model.train() (which also flips the frozen encoder to train
mode), so both modes are checked.

  CUDA_VISIBLE_DEVICES=0 python scripts/verify_cache.py --split val --n-episodes 21
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import paths  # noqa: E402
from harness import encoders  # noqa: E402
from harness.feature_store import FeatureStore  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="dinov2_vits14")
    ap.add_argument("--dataset", default="pusht_noise")
    ap.add_argument("--split", required=True)
    ap.add_argument("--n-episodes", type=int, default=8)
    ap.add_argument("--frames-per-episode", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write a JSON report here")
    args = ap.parse_args()
    paths.require_pinned_gpu()

    from datasets.pusht_dset import PushTDataset
    from models.proprio import ProprioceptiveEmbedding
    from models.visual_world_model import VWorldModel

    store = FeatureStore(paths.CACHE_ROOT / args.encoder / args.dataset / args.split)
    dset = PushTDataset(transform=encoders.dataset_transform(224),
                        data_path=str(paths.DATASET_DIR / args.dataset / args.split))
    device = torch.device("cuda:0")
    enc = encoders.get(args.encoder).build().to(device)
    for p in enc.parameters():
        p.requires_grad = False
    wm = VWorldModel(image_size=224, num_hist=3, num_pred=1, encoder=enc,
                     proprio_encoder=ProprioceptiveEmbedding(num_frames=1, in_chans=4, emb_dim=10),
                     action_encoder=ProprioceptiveEmbedding(num_frames=1, in_chans=10, emb_dim=10),
                     decoder=None, predictor=None, proprio_dim=10, action_dim=10, concat_dim=1,
                     num_action_repeat=1, num_proprio_repeat=1, train_encoder=False).to(device)

    # The upstream path with PyTorch defaults is not batch-invariant (cuDNN picks a TF32
    # patch-embed conv at batch >= ~24), so "bit-identical" is the wrong bar. Report the cache
    # against exact fp32 (should be fp16 rounding only) and against upstream defaults, next to
    # upstream's own batch-1 vs batch-n spread.
    rng = np.random.default_rng(args.seed)
    n_avail = store.complete_episodes()
    eps = rng.choice(n_avail, size=min(args.n_episodes, n_avail), replace=False)
    keys = ("cache_vs_exact_fp32", "cache_vs_upstream_default_tf32", "upstream_default_batch1_vs_batchn",
            "upstream_train_vs_eval_mode")
    acc = {k: {"max": 0.0, "se": 0.0} for k in keys}
    n_el, sq_ref, total = 0, 0.0, 0

    def add(k, a, b):
        d = (a.float() - b.float())
        acc[k]["max"] = max(acc[k]["max"], d.abs().max().item())
        acc[k]["se"] += d.pow(2).sum().item()

    for ep in eps:
        T = int(store.seq_lengths[ep])
        ts = np.sort(rng.choice(T, size=min(args.frames_per_episode, T), replace=False))
        obs, _, _, _ = dset.get_frames(int(ep), list(ts))
        obs = {k: v[None].to(device) for k, v in obs.items()}
        cached = torch.from_numpy(np.stack([store.frames(int(ep), int(t), int(t) + 1)[0] for t in ts])).to(device)
        with torch.no_grad():
            torch.backends.cudnn.allow_tf32 = True   # upstream default
            wm.train()
            ref_train = wm.encode_obs(obs)["visual"][0]  # (n, P, D) fp32
            wm.eval()
            ref = wm.encode_obs(obs)["visual"][0]
            ref_b1 = torch.cat([wm.encode_obs({k: v[:, i:i + 1] for k, v in obs.items()})["visual"][0]
                                for i in range(len(ts))])
            torch.backends.cudnn.allow_tf32 = False  # exact fp32
            ref_exact = wm.encode_obs(obs)["visual"][0]
        add("cache_vs_exact_fp32", cached, ref_exact)
        add("cache_vs_upstream_default_tf32", cached, ref)
        add("upstream_default_batch1_vs_batchn", ref_b1, ref)
        add("upstream_train_vs_eval_mode", ref_train, ref)
        n_el += ref.numel()
        sq_ref += ref.pow(2).sum().item()
        total += len(ts)

    rms_ref = (sq_ref / n_el) ** 0.5
    report = {
        "split": args.split, "episodes_checked": [int(e) for e in eps], "frames_checked": total,
        "feature_rms": rms_ref,
        **{k: {"max_abs": v["max"], "mse": v["se"] / n_el, "rel_rms": (v["se"] / n_el) ** 0.5 / rms_ref}
           for k, v in acc.items()},
    }
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

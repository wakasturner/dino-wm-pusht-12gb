#!/usr/bin/env python
"""Val losses of any upstream-format checkpoint (published or ours) on the cached val split,
through upstream VWorldModel with the original attention, fp32, eval mode. Same val slices
(seed 0 permutation) for every checkpoint, so numbers are directly comparable.

  CUDA_VISIBLE_DEVICES=0 python scripts/val_loss_ckpt.py <ckpt.pth> [<ckpt.pth> ...] [--out f.json]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import paths  # noqa: E402
from harness.cached import CachedFeatureEncoder, CachedSlices  # noqa: E402
from harness.feature_store import FeatureStore  # noqa: E402

import hydra  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--encoder", default="dinov2_vits14")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    paths.require_pinned_gpu()
    from utils import seed as upstream_seed
    with initialize_config_dir(config_dir=str(paths.UPSTREAM / "conf"), version_base=None):
        cfg = compose("train", overrides=["env=pusht", "has_decoder=False", "env.dataset.n_rollout=null"])
    upstream_seed(0)
    slicers, _ = hydra.utils.call(cfg.env.dataset, num_hist=cfg.num_hist, num_pred=cfg.num_pred, frameskip=cfg.frameskip)
    store = FeatureStore(paths.CACHE_ROOT / args.encoder / "pusht_noise" / "val")
    val = CachedSlices(slicers["valid"], store)
    dev = torch.device("cuda:0")
    out = {}
    for p in args.ckpts:
        ck = torch.load(p, map_location=dev)
        model = hydra.utils.instantiate(
            cfg.model, encoder=CachedFeatureEncoder(store.D, args.encoder), proprio_encoder=ck["proprio_encoder"],
            action_encoder=ck["action_encoder"], predictor=ck["predictor"], decoder=None,
            proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim, concat_dim=cfg.concat_dim,
            num_action_repeat=cfg.num_action_repeat, num_proprio_repeat=cfg.num_proprio_repeat).to(dev)
        model.eval()  # upstream VWorldModel.eval() returns None, so don't chain it
        tot, n = {}, 0
        with torch.no_grad():
            for obs, act, _ in torch.utils.data.DataLoader(val, batch_size=16, num_workers=4):
                obs = {k: v.to(dev) for k, v in obs.items()}
                _, _, _, _, c = model(obs, act.to(dev))
                for k, v in c.items():
                    tot[k] = tot.get(k, 0.0) + v.item() * act.shape[0]
                n += act.shape[0]
        out[p] = {"epoch": ck.get("epoch"), **{k: v / n for k, v in tot.items()}, "val_slices": n}
        print(json.dumps({"ckpt": p, **out[p]}), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

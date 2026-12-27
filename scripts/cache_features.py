#!/usr/bin/env python
"""Run a frozen encoder once over a DINO-WM dataset split and write patch features
in the fixed layout of harness/feature_store.py. Resumable at shard granularity:
re-running skips complete shards and redoes the (at most one) partial shard.

  CUDA_VISIBLE_DEVICES=0 python scripts/cache_features.py --encoder dinov2_vits14 --split val
  CUDA_VISIBLE_DEVICES=0 python scripts/cache_features.py --encoder dinov2_vits14 --split train [--max-shards 2]

Numerics: encoder runs in exact fp32 -- TF32 off for matmul AND cuDNN. PyTorch's default
cudnn.allow_tf32=True (which upstream runs with) makes the patch-embed conv pick a TF32
kernel at batch >= ~24, giving 3-7e-4 relative error that depends on batch size; with it
off, features are batch-invariant to ~4e-6. Stored as float16 (+2e-4 relative; the fp32
train cache would be ~704 GB). verify_cache.py measures all of this.
"""
import argparse
import hashlib
import json
import pickle
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import paths  # noqa: E402
from harness import encoders  # noqa: E402
from harness.feature_store import DTYPE, ShardWriter, shard_name  # noqa: E402

import decord  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from einops import rearrange  # noqa: E402

IMG_SIZE = 224


class EpisodeFrames(torch.utils.data.Dataset):
    """uint8 frames [0, seq_len) of each episode, read the way PushTDataset.get_frames reads them."""

    def __init__(self, obses_dir: Path, episodes, seq_lengths):
        self.obses_dir, self.episodes, self.seq_lengths = obses_dir, list(episodes), seq_lengths

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, k):
        ep = self.episodes[k]
        vr = decord.VideoReader(str(self.obses_dir / f"episode_{ep:03d}.mp4"), num_threads=1)
        frames = vr.get_batch(list(range(int(self.seq_lengths[ep])))).asnumpy()  # T H W C uint8
        return ep, torch.from_numpy(frames)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="dinov2_vits14")
    ap.add_argument("--dataset", default="pusht_noise")
    ap.add_argument("--split", required=True, choices=["train", "val"])
    ap.add_argument("--shard-size", type=int, default=256)
    ap.add_argument("--max-shards", type=int, default=None, help="stop after this many shards (smoke tests)")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out-root", default=str(paths.CACHE_ROOT))
    args = ap.parse_args()
    paths.require_pinned_gpu()

    src = paths.DATASET_DIR / args.dataset / args.split
    seq_lengths = np.asarray(pickle.load(open(src / "seq_lengths.pkl", "rb")), dtype=np.int64)
    ep_offsets = np.concatenate([[0], np.cumsum(seq_lengths)]).astype(np.int64)
    n_ep = len(seq_lengths)
    n_shards = -(-n_ep // args.shard_size)
    out = Path(args.out_root) / args.encoder / args.dataset / args.split
    out.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    spec = encoders.get(args.encoder)
    enc = spec.build().to(device).eval()
    for p in enc.parameters():
        p.requires_grad = False
    ds_tf = encoders.dataset_transform(IMG_SIZE)
    model_tf = encoders.model_side_transform(enc, IMG_SIZE)

    @torch.inference_mode()
    def encode(frames_u8):  # (T, H, W, C) uint8 -> (T, P, D) fp32
        x = frames_u8.to(device, non_blocking=True).float() / 255.0  # PushTDataset.get_frames
        x = rearrange(x, "T H W C -> T C H W")
        x = ds_tf(x)               # dataset-side transform
        x = model_tf(x)            # VWorldModel.encoder_transform
        return enc(x)

    with torch.inference_mode():
        P, D = encode(torch.zeros(1, IMG_SIZE, IMG_SIZE, 3, dtype=torch.uint8)).shape[1:]

    meta = {
        "layout_version": 1,
        "encoder_id": args.encoder,
        "encoder_class": f"{type(enc).__module__}.{type(enc).__name__}",
        "encoder_name_attr": enc.name,
        "encoder_hydra_cfg": spec.hydra_cfg,
        "provenance": spec.provenance,
        "dataset": args.dataset, "split": args.split, "source": str(src),
        "seq_lengths_sha256": sha256_file(src / "seq_lengths.pkl"),
        "n_episodes": int(n_ep), "n_frames": int(ep_offsets[-1]), "shard_size": args.shard_size,
        "n_shards": int(n_shards), "P": int(P), "D": int(D),
        "dtype": np.dtype(DTYPE).name, "compute_dtype": "float32",
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "dataset_transform": repr(ds_tf), "model_side_transform": repr(model_tf),
        "img_size": IMG_SIZE,
        "upstream_commit": paths.upstream_commit(),
        "script": str(Path(__file__).resolve()), "script_sha256": sha256_file(Path(__file__).resolve()),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "decord": decord.__version__, "numpy": np.__version__},
        "gpu": torch.cuda.get_device_name(0),
    }
    meta_path = out / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        for k in ("encoder_id", "encoder_hydra_cfg", "n_episodes", "n_frames", "shard_size", "P", "D", "dtype",
                  "seq_lengths_sha256", "dataset_transform", "model_side_transform", "tf32_cudnn"):
            if old.get(k) != meta[k]:
                raise SystemExit(f"existing cache at {out} disagrees on {k}: {old.get(k)} vs {meta[k]}")
        meta["created"] = old.get("created")
    else:
        meta["created"] = datetime.now().isoformat(timespec="seconds")
    meta["status"] = "in_progress"
    meta_path.write_text(json.dumps(meta, indent=2))
    np.savez(out / "index.npz", seq_lengths=seq_lengths, ep_offsets=ep_offsets, shard_size=args.shard_size)
    print(f"[cache] {args.encoder} {args.dataset}/{args.split}: {n_ep} episodes, {ep_offsets[-1]} frames, "
          f"P={P} D={D} -> {out} ({n_shards} shards of {args.shard_size})", flush=True)

    io = ThreadPoolExecutor(max_workers=1)  # preserves append order; overlaps disk writes with GPU
    t_all, done_now = time.time(), 0
    shards = range(n_shards) if args.max_shards is None else range(min(n_shards, args.max_shards))
    for s in shards:
        if (out / shard_name(s)).exists():
            continue
        eps = range(s * args.shard_size, min((s + 1) * args.shard_size, n_ep))
        n_frames = int(ep_offsets[eps[-1] + 1] - ep_offsets[eps[0]])
        writer = ShardWriter(out / shard_name(s), n_frames, P, D)
        loader = torch.utils.data.DataLoader(EpisodeFrames(src / "obses", eps, seq_lengths), batch_size=None,
                                             num_workers=args.num_workers, pin_memory=True, prefetch_factor=4)
        t0, expect, futs = time.time(), eps[0], []
        for ep, frames in loader:
            assert ep == expect, (ep, expect)  # DataLoader keeps order; layout depends on it
            expect += 1
            feats = encode(frames).to(torch.float16).cpu().numpy()
            futs.append(io.submit(writer.append, feats))
        for f in futs:
            f.result()
        writer.close()
        dt = time.time() - t0
        done_now += n_frames
        print(f"[cache] shard {s + 1}/{n_shards} eps {eps[0]}-{eps[-1]} {n_frames} frames {dt:.1f}s "
              f"({n_frames / dt:.0f} fr/s) | session {done_now} frames {time.time() - t_all:.0f}s", flush=True)

    if all((out / shard_name(s)).exists() for s in range(n_shards)):
        meta["status"] = "complete"
        meta["completed"] = datetime.now().isoformat(timespec="seconds")
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"[cache] COMPLETE {out}", flush=True)


if __name__ == "__main__":
    main()

"""Fixed (non-learned) projection of an encoder's patch features to the common dimension.

Why fixed: it must be applied identically to cached features at training time and inside
the encoder at plan time, and it cannot be trained jointly with the predictor. The loss is an
MSE in the projected space, so a learnable projection collapses (W -> 0 drives the loss to 0).

  z_common = ((z - mean) @ W) * scale            z: (..., D_in) -> (..., D_out)

methods
  identity   D_in == D_out; mean = 0, W = I, scale = 1 (the DINOv2 reproduction arm)
  pca        top-D_out principal directions of the (patch-pooled) train features, no whitening;
             optional global `scale` so the projected features' RMS matches a reference arm
             (keeps the planner objective's visual-vs-proprio balance, alpha, comparable).
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class Projection(nn.Module):
    def __init__(self, mean: np.ndarray, W: np.ndarray, scale: float, meta: dict = None):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("W", torch.as_tensor(W, dtype=torch.float32))
        self.scale = float(scale)
        self.meta = meta or {}
        self.d_in, self.d_out = self.W.shape

    def forward(self, z):
        return ((z - self.mean) @ self.W) * self.scale

    @classmethod
    def load(cls, path):
        f = np.load(path, allow_pickle=False)
        return cls(f["mean"], f["W"], float(f["scale"]), json.loads(str(f["meta"])))


def projection_id(method: str, d_out: int, rms_ref: str = None) -> str:
    return f"{method}{d_out}" + (f"_rms-{rms_ref}" if rms_ref else "")


def sample_features(store, n_frames: int, seed: int = 0) -> np.ndarray:
    """(n_frames * P, D) float64 sample of train patch features from complete shards."""
    rng = np.random.default_rng(seed)
    n_ep = store.complete_episodes()
    eps = rng.integers(0, n_ep, size=n_frames)
    rows = []
    for ep in eps:
        t = int(rng.integers(0, store.seq_lengths[ep]))
        rows.append(store.frames(int(ep), t, t + 1)[0])
    return np.concatenate(rows).astype(np.float64)


def _moments(X: np.ndarray):
    """mean (D,) and population covariance (D, D) in float64, accumulated in chunks on the GPU
    when present (np.cov on ~400K x 768 on a CPU shared with video decoding took > 10 min)."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    D = X.shape[1]
    s = torch.zeros(D, dtype=torch.float64, device=dev)
    ss = torch.zeros(D, D, dtype=torch.float64, device=dev)
    for i in range(0, len(X), 65536):
        c = torch.from_numpy(X[i:i + 65536]).to(dev)
        s += c.sum(0)
        ss += c.T @ c
    mean = s / len(X)
    cov = ss / len(X) - torch.outer(mean, mean)
    return mean.cpu().numpy(), cov.cpu().numpy()


def fit(store, out_path: Path, method: str, d_out: int, n_frames: int = 2000, seed: int = 0,
        target_rms: float = None, rms_ref: str = None) -> Projection:
    X = sample_features(store, n_frames, seed)
    D = X.shape[1]
    if method == "identity":
        assert D == d_out, f"identity needs D_in == D_out, got {D} vs {d_out}"
        mean, W = np.zeros(D), np.eye(D)
        evr = 1.0
        rms = float(np.sqrt((X ** 2).mean()))
    elif method == "pca":
        mean, C = _moments(X)
        evals, evecs = np.linalg.eigh(C)
        order = np.argsort(evals)[::-1]
        evals, evecs = evals[order], evecs[:, order]
        W = evecs[:, :d_out]
        evr = float(evals[:d_out].sum() / evals.sum())
        rms = float(np.sqrt(evals[:d_out].sum() / d_out))  # projected sample is centered
    else:
        raise ValueError(method)
    scale = 1.0 if target_rms is None else target_rms / rms
    meta = {"method": method, "d_in": int(D), "d_out": int(d_out), "fit_frames": n_frames,
            "fit_vectors": int(X.shape[0]), "seed": seed, "explained_variance_ratio": evr,
            "rms_before_scale": rms, "target_rms": target_rms, "rms_ref": rms_ref, "scale": scale,
            "source_cache": str(store.dir), "created": datetime.now().isoformat(timespec="seconds")}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, mean=mean.astype(np.float32), W=W.astype(np.float32), scale=np.float64(scale),
             meta=np.array(json.dumps(meta)))
    return Projection.load(out_path)


def feature_rms(store, n_frames: int = 2000, seed: int = 0) -> float:
    X = sample_features(store, n_frames, seed)
    return float(np.sqrt((X ** 2).mean()))

"""Glue that lets upstream's VWorldModel train from cached features instead of pixels."""
import torch
import torch.nn as nn
from einops import rearrange

from harness.feature_store import FeatureStore


class CachedFeatureEncoder(nn.Module):
    """Stands in for the frozen encoder during training: obs["visual"] already holds its
    output (b*t, P, D). The name must not contain "dino", so VWorldModel's
    encoder_transform (the Resize(196) that the cache already applied) becomes identity."""

    def __init__(self, emb_dim: int, source_encoder_id: str, projection: nn.Module = None):
        super().__init__()
        self.projection = projection  # harness.projection.Projection (fixed) or None for identity
        self.emb_dim = emb_dim if projection is None else projection.d_out
        self.latent_ndim = 2
        self.patch_size = None
        self.name = "cached_features"
        self.source_encoder_id = source_encoder_id

    def forward(self, x):
        x = x.float()
        return x if self.projection is None else self.projection(x)


class CachedSlices(torch.utils.data.Dataset):
    """Same samples, same order as upstream's TrajSlicerDataset.__getitem__, with
    obs["visual"] read from the feature cache instead of decoding video."""

    def __init__(self, slicer, store: FeatureStore):
        self.slicer, self.store = slicer, store
        traj = slicer.dataset
        n = len(traj.seq_lengths)
        assert n <= store.n_episodes, (n, store.n_episodes)
        assert [int(x) for x in traj.seq_lengths] == [int(x) for x in store.seq_lengths[:n]], \
            "cache episode lengths disagree with the dataset"
        need = int(max(i for i, _, _ in slicer.slices)) + 1 if len(slicer.slices) else 0
        have = store.complete_episodes()
        assert need <= have, f"slices need episodes < {need} but only {have} are cached"

    def __len__(self):
        return len(self.slicer.slices)

    def __getitem__(self, idx):
        i, start, end = (int(x) for x in self.slicer.slices[idx])
        fs, nf, traj = self.slicer.frameskip, self.slicer.num_frames, self.slicer.dataset
        visual = torch.from_numpy(self.store.frames(i, start, end, fs))       # (nf, P, D) fp16
        proprio = traj.proprios[i, start:end:fs]
        state = traj.states[i, start:end:fs]
        act = rearrange(traj.actions[i, start:end], "(n f) d -> n (f d)", n=nf)
        return {"visual": visual, "proprio": proprio}, act, state

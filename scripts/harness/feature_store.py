"""Fixed on-disk layout for frozen-encoder patch features.

  <CACHE_ROOT>/<encoder_id>/<dataset>/<split>/
      meta.json            provenance + shape/dtype + status ("in_progress" | "complete")
      index.npz            seq_lengths[n_ep], ep_offsets[n_ep+1] (global frame offsets), shard_size
      shard_00000.npy      float16 (n_frames_in_shard, P, D): episodes [0, shard_size), frames in time order
      shard_00001.npy      episodes [shard_size, 2*shard_size), ...

Frame t of episode i lives in shard i // shard_size at row
ep_offsets[i] - ep_offsets[shard_first_episode] + t. A shard file exists only once
fully written (written as .npy.partial, fsync'd, then renamed), so its presence
means complete. Shards are plain .npy and can be opened with np.load(mmap_mode="r").
"""
import json
import os
from pathlib import Path

import numpy as np

DTYPE = np.float16


def shard_name(s: int) -> str:
    return f"shard_{s:05d}.npy"


class ShardWriter:
    """Streams one shard to disk episode by episode. Append-only: preallocating would write every
    shard twice on file systems that zero-fill extended files."""

    def __init__(self, path: Path, n_frames: int, P: int, D: int):
        self.final = Path(path)
        self.tmp = self.final.with_suffix(".npy.partial")
        self.shape = (n_frames, P, D)
        self.rows = 0
        self.f = open(self.tmp, "wb")
        np.lib.format.write_array_header_1_0(
            self.f, {"descr": np.lib.format.dtype_to_descr(np.dtype(DTYPE)),
                     "fortran_order": False, "shape": self.shape})
        self.header_len = self.f.tell()

    def append(self, feats: np.ndarray):
        assert feats.dtype == DTYPE and feats.shape[1:] == self.shape[1:], feats.shape
        self.f.write(np.ascontiguousarray(feats).tobytes())
        self.rows += feats.shape[0]

    def close(self):
        assert self.rows == self.shape[0], f"wrote {self.rows} rows, expected {self.shape[0]}"
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()
        expected = self.header_len + int(np.prod(self.shape)) * np.dtype(DTYPE).itemsize
        assert self.tmp.stat().st_size == expected, (self.tmp.stat().st_size, expected)
        os.replace(self.tmp, self.final)


class FeatureStore:
    """Read side. Opens shards lazily (per process, so it is safe in DataLoader workers)."""

    def __init__(self, split_dir):
        self.dir = Path(split_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        idx = np.load(self.dir / "index.npz")
        self.seq_lengths = idx["seq_lengths"]
        self.ep_offsets = idx["ep_offsets"]
        self.shard_size = int(idx["shard_size"])
        self.P, self.D = self.meta["P"], self.meta["D"]
        self._shards = {}

    @property
    def n_episodes(self):
        return len(self.seq_lengths)

    def shard_of(self, ep: int) -> int:
        return ep // self.shard_size

    def shard_complete(self, s: int) -> bool:
        return (self.dir / shard_name(s)).exists()

    def complete_episodes(self) -> int:
        """Number of leading episodes whose shards are all on disk."""
        n_shards = -(-self.n_episodes // self.shard_size)
        s = 0
        while s < n_shards and self.shard_complete(s):
            s += 1
        return min(s * self.shard_size, self.n_episodes)

    def _shard(self, s: int) -> np.ndarray:
        if s not in self._shards:
            self._shards[s] = np.load(self.dir / shard_name(s), mmap_mode="r")
        return self._shards[s]

    def frames(self, ep: int, start: int, stop: int, step: int = 1) -> np.ndarray:
        """Features of episode `ep`, frames [start:stop:step] -> (n, P, D) float16 (a copy)."""
        s = self.shard_of(ep)
        base = self.ep_offsets[ep] - self.ep_offsets[s * self.shard_size]
        assert 0 <= start and stop <= self.seq_lengths[ep], (ep, start, stop)
        return np.array(self._shard(s)[base + start: base + stop: step])

"""Audio pools: all clips of one role/split stored as a single flat int16 file
(memory-mapped at training time) plus a small index. Fast random access, low RAM,
works the same on Windows and Linux.

Layout:  <prepared>/<role>_<split>.bin   int16 samples, concatenated
         <prepared>/<role>_<split>.npz   offsets, lengths, ww_start, ww_end (samples, -1 = unknown)
         <prepared>/<role>_<split>.json  per-item meta: source, speaker, name
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROLES = ("positive", "negative", "confusable", "speech", "noise", "rir", "mined")
SPLITS = ("train", "val", "test")


class PoolWriter:
    def __init__(self, root: str | Path, role: str, split: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.stem = self.root / f"{role}_{split}"
        self._f = open(self.stem.with_suffix(".bin"), "wb")
        self.offsets, self.lengths, self.ws, self.we, self.meta = [], [], [], [], []
        self._pos = 0

    def add(self, x_i16: np.ndarray, ww: tuple[int, int] | None = None, **meta) -> None:
        x_i16 = np.ascontiguousarray(x_i16, dtype=np.int16)
        if len(x_i16) == 0:
            return
        self._f.write(x_i16.tobytes())
        self.offsets.append(self._pos)
        self.lengths.append(len(x_i16))
        self.ws.append(-1 if ww is None else int(ww[0]))
        self.we.append(-1 if ww is None else int(ww[1]))
        self.meta.append(meta)
        self._pos += len(x_i16)

    def __len__(self) -> int:
        return len(self.lengths)

    def close(self) -> None:
        self._f.close()
        np.savez(self.stem.with_suffix(".npz"),
                 offsets=np.asarray(self.offsets, np.int64),
                 lengths=np.asarray(self.lengths, np.int64),
                 ww_start=np.asarray(self.ws, np.int64),
                 ww_end=np.asarray(self.we, np.int64))
        with open(self.stem.with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False)


class Pool:
    """Read-only pool. The memmap is opened lazily so the object pickles cheaply
    into DataLoader workers (needed on Windows, which spawns workers)."""

    def __init__(self, root: str | Path, role: str, split: str):
        self.stem = Path(root) / f"{role}_{split}"
        self.role, self.split = role, split
        if self.stem.with_suffix(".npz").exists():
            idx = np.load(self.stem.with_suffix(".npz"))
            self.offsets, self.lengths = idx["offsets"], idx["lengths"]
            self.ww_start, self.ww_end = idx["ww_start"], idx["ww_end"]
        else:
            z = np.zeros(0, np.int64)
            self.offsets = self.lengths = self.ww_start = self.ww_end = z
        self._mm = None
        self._meta = None

    @staticmethod
    def exists(root, role, split) -> bool:
        p = Path(root) / f"{role}_{split}.npz"
        return p.exists() and len(np.load(p)["lengths"]) > 0

    @property
    def data(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.stem.with_suffix(".bin"), dtype=np.int16, mode="r")
        return self._mm

    @property
    def meta(self) -> list[dict]:
        if self._meta is None:
            p = self.stem.with_suffix(".json")
            self._meta = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        return self._meta

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_mm"] = None
        d["_meta"] = None
        return d

    def __len__(self) -> int:
        return len(self.lengths)

    @property
    def total_seconds(self) -> float:
        return float(self.lengths.sum()) / 16000.0

    def get(self, i: int) -> np.ndarray:
        o, n = int(self.offsets[i]), int(self.lengths[i])
        return np.array(self.data[o:o + n])

    def word(self, i: int) -> tuple[int, int]:
        return int(self.ww_start[i]), int(self.ww_end[i])

    def random_crop(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Random n-sample crop; short items are placed at a random offset in zeros."""
        i = int(rng.integers(len(self)))
        L = int(self.lengths[i])
        o = int(self.offsets[i])
        if L >= n:
            s = int(rng.integers(L - n + 1))
            return np.array(self.data[o + s:o + s + n])
        out = np.zeros(n, np.int16)
        s = int(rng.integers(n - L + 1))
        out[s:s + L] = self.data[o:o + L]
        return out

    def concat(self, max_seconds: float | None = None, gap_s: float = 0.3,
               seed: int = 0) -> np.ndarray:
        """All items concatenated (with short silence gaps) into one long stream —
        used for false-accepts-per-hour measurement and hard-negative mining."""
        order = np.random.default_rng(seed).permutation(len(self))
        gap = np.zeros(int(16000 * gap_s), np.int16)
        parts, total = [], 0
        limit = None if max_seconds is None else int(max_seconds * 16000)
        for i in order:
            x = self.get(int(i))
            parts += [x, gap]
            total += len(x) + len(gap)
            if limit is not None and total >= limit:
                break
        return np.concatenate(parts) if parts else np.zeros(0, np.int16)

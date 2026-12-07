"""Training sampler: builds fixed-length windows on CPU workers.

Each example is (target int16[W], background int16[W], label, category).
The GPU side (augment.py) then mixes background, reverb, EQ and level.

Labelling rule: a window is POSITIVE only if the WHOLE word "Akylai" is inside
it. Pieces of the word (onset "акы…", suffix "…лай") are NEGATIVE ("truncated"
category). That makes the model fire only after the full word, and forces it to
hear the "акы" onset — exactly what separates Akylai from кулай / алтынай / ылай.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from torch.utils.data import IterableDataset, get_worker_info

from .pools import Pool

CATS = ["positive", "negative", "confusable", "truncated", "speech", "noise", "silence", "mined"]
CAT_ID = {c: i for i, c in enumerate(CATS)}
_SPEED_RATIOS = [(r, 100) for r in range(80, 121, 2)]


def speed_perturb(x: np.ndarray, factor: float) -> tuple[np.ndarray, float]:
    """factor > 1 = faster/shorter. Returns new signal and length scale."""
    up, down = min(_SPEED_RATIOS, key=lambda r: abs(r[1] / r[0] - factor))
    y = resample_poly(x.astype(np.float32), up, down)
    return np.clip(y, -32768, 32767).astype(np.int16), up / down


class WakeWindowDataset(IterableDataset):
    def __init__(self, cfg: dict, split: str = "train", seed: int = 0):
        super().__init__()
        self.cfg = cfg
        self.sr = cfg["sample_rate"]
        self.W = int(cfg["window_sec"] * self.sr)
        self.aug = cfg["augment"]
        self.seed = seed
        root = Path(cfg["paths"]["prepared"])
        self.pools = {r: Pool(root, r, split) for r in
                      ["positive", "negative", "confusable", "speech", "noise"]}
        self.pools["mined"] = Pool(root, "mined", split)
        w = dict(cfg["sampling"])
        # drop categories with no data, renormalise
        need = {"positive": "positive", "negative": "negative", "confusable": "confusable",
                "truncated": "positive", "speech": "speech", "noise": "noise", "mined": "mined"}
        for c, pool in need.items():
            if len(self.pools[pool]) == 0:
                w[c] = 0.0
        if w.get("positive", 0) == 0:
            raise RuntimeError(f"No positives in the '{split}' split — run prepare_data.py first.")
        self.cats = [c for c in CATS if w.get(c, 0) > 0]
        p = np.array([w[c] for c in self.cats], np.float64)
        self.probs = p / p.sum()
        self.bg_pools = [self.pools[r] for r in ("speech", "noise") if len(self.pools[r])]

    # ---- helpers -----------------------------------------------------------------
    def _place(self, rng, seg: np.ndarray) -> np.ndarray:
        out = np.zeros(self.W, np.int16)
        if len(seg) >= self.W:
            s = int(rng.integers(len(seg) - self.W + 1))
            return seg[s:s + self.W].copy()
        s = int(rng.integers(self.W - len(seg) + 1))
        out[s:s + len(seg)] = seg
        return out

    def _word(self, rng):
        """Random positive with (tight) word bounds, optionally speed-perturbed."""
        P = self.pools["positive"]
        for _ in range(20):
            i = int(rng.integers(len(P)))
            x = P.get(i)
            s, e = P.word(i)
            if s < 0 or e <= s:
                s, e = 0, len(x)
            if rng.random() < self.aug["p_speed"]:
                f = rng.uniform(*self.aug["speed"])
                x, k = speed_perturb(x, f)
                s, e = int(s * k), min(len(x), int(e * k))
            if 0.2 * self.sr <= e - s <= self.W - int(0.1 * self.sr):
                return x, s, e
        return x, s, min(e, s + self.W - int(0.1 * self.sr))

    def _with_context(self, rng, x, s, e, keep_s, keep_e) -> np.ndarray:
        """Put x[keep_s:keep_e] (plus a little natural context) in the window and
        optionally glue other speech before/after it."""
        pre = int(rng.uniform(0, 0.25) * self.sr)
        post = int(rng.uniform(0, 0.25) * self.sr)
        a, b = max(0, keep_s - pre), min(len(x), keep_e + post)
        seg = x[a:b]
        if len(seg) > self.W:
            seg = seg[:self.W]
        out = np.zeros(self.W, np.int16)
        off = int(rng.integers(self.W - len(seg) + 1))
        out[off:off + len(seg)] = seg
        sp = self.pools["speech"]
        if len(sp) and rng.random() < self.aug["p_context_speech"]:
            gap = int(rng.uniform(0.05, 0.3) * self.sr)
            if rng.random() < 0.5:   # speech AFTER the word
                start = off + len(seg) + gap
                if start < self.W:
                    out[start:] = sp.random_crop(rng, self.W - start)
            else:                    # speech BEFORE the word
                end = off - gap
                if end > 0:
                    out[:end] = sp.random_crop(rng, end)
        return out

    # ---- categories --------------------------------------------------------------
    def make(self, rng, cat: str) -> tuple[np.ndarray, int]:
        if cat == "positive":
            x, s, e = self._word(rng)
            return self._with_context(rng, x, s, e, s, e), 1
        if cat == "truncated":
            x, s, e = self._word(rng)
            L = e - s
            if rng.random() < 0.5:   # onset piece: "акы…" — word not finished yet
                k = int(L * rng.uniform(*self.aug["truncated_onset_keep"]))
                seg = x[max(0, s - int(0.2 * self.sr)): s + k]
            else:                    # suffix piece: "…лай" — rhymes with кулай / алтынай
                k = int(L * rng.uniform(*self.aug["truncated_suffix_keep"]))
                seg = x[e - k: min(len(x), e + int(0.2 * self.sr))]
            return self._with_context(rng, seg, 0, len(seg), 0, len(seg)), 0
        if cat in ("negative", "confusable"):
            P = self.pools[cat]
            x = P.get(int(rng.integers(len(P))))
            if rng.random() < self.aug["p_speed"]:
                x, _ = speed_perturb(x, rng.uniform(*self.aug["speed"]))
            return self._place(rng, x), 0
        if cat in ("speech", "noise", "mined"):
            return self.pools[cat].random_crop(rng, self.W), 0
        if cat == "silence":
            return np.zeros(self.W, np.int16), 0
        raise ValueError(cat)

    def background(self, rng) -> tuple[np.ndarray, int]:
        if not self.bg_pools:
            return np.zeros(self.W, np.int16), 0
        P = self.bg_pools[int(rng.integers(len(self.bg_pools)))]
        return P.random_crop(rng, self.W), 1

    def sample(self, rng):
        cat = self.cats[int(rng.choice(len(self.cats), p=self.probs))]
        x, y = self.make(rng, cat)
        bg, has_bg = self.background(rng)
        bg2, has_bg2 = self.background(rng)
        return x, bg, bg2, has_bg, has_bg2, y, CAT_ID[cat]

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi else 0
        rng = np.random.default_rng([self.seed, wid, int(torch.initial_seed() % 2**31)])
        while True:
            x, bg, bg2, hb, hb2, y, c = self.sample(rng)
            yield (torch.from_numpy(x), torch.from_numpy(bg), torch.from_numpy(bg2),
                   torch.tensor(hb), torch.tensor(hb2), torch.tensor(y, dtype=torch.float32),
                   torch.tensor(c))

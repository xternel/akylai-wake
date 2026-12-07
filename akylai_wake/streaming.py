"""Streaming scoring + detection logic, shared by validation, evaluation and mining.

Score k belongs to the window that ENDS at sample hop*(k+1) of the input stream —
exactly what the device sees when it runs the model after each 1280-sample chunk.
"""
from __future__ import annotations

import numpy as np
import torch


class TorchScorer:
    """Wraps a WakeModel (or anything audio(B,N)->logits) for long-stream scoring."""

    name = "new_model"

    def __init__(self, model, window: int, hop: int, device="cpu", batch: int = 512,
                 logits: bool = True):
        self.model, self.window, self.hop = model, window, hop
        self.device, self.batch, self.logits = device, batch, logits

    @torch.no_grad()
    def score(self, audio: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        padded = torch.cat([torch.zeros(self.window), x])
        if len(x) < self.hop:
            return np.zeros(0, np.float32)
        wins = padded[self.hop:].unfold(0, self.window, self.hop)
        out = []
        for i in range(0, len(wins), self.batch):
            b = wins[i:i + self.batch].to(self.device)
            y = self.model(b)
            out.append((torch.sigmoid(y) if self.logits else y).float().cpu())
        return torch.cat(out).numpy()


def detect(scores: np.ndarray, thr: float, min_consecutive: int = 2,
           refractory: int = 25) -> np.ndarray:
    """Frame indices where the detector fires: `min_consecutive` frames >= thr,
    then silent for `refractory` frames."""
    if len(scores) == 0:
        return np.zeros(0, np.int64)
    above = scores >= thr
    if min_consecutive > 1:
        # run-length: frame t qualifies if the last k frames are all above
        c = np.convolve(above.astype(np.int32), np.ones(min_consecutive, np.int32), "full")[:len(above)]
        q = c >= min_consecutive
    else:
        q = above
    cand = np.flatnonzero(q & ~np.concatenate([[False], q[:-1]]))  # rising edges
    if len(cand) == 0:
        return cand
    keep, last = [], -10**12
    for t in cand:
        if t - last > refractory:
            keep.append(t)
            last = t
    return np.asarray(keep, np.int64)


def sweep_thresholds(n: int = 99) -> np.ndarray:
    lin = np.linspace(0.01, 0.95, n - 20)
    hi = 1 - np.logspace(-1.3, -4, 20)       # dense near 1.0 (0.95 … 0.9999)
    return np.unique(np.concatenate([lin, hi]))


def fa_per_hour(scores: np.ndarray, hop: int, thresholds, sr=16000, **det) -> np.ndarray:
    hours = len(scores) * hop / sr / 3600
    return np.array([len(detect(scores, t, **det)) / max(hours, 1e-9) for t in thresholds])


def recall_at(scores: np.ndarray, targets: list[tuple[int, int]], thresholds, **det) -> np.ndarray:
    """targets: per utterance [first_ok_frame, last_ok_frame]. Hit if any event inside."""
    lo = np.array([a for a, _ in targets])
    hi = np.array([b for _, b in targets])
    res = []
    for t in thresholds:
        ev = detect(scores, t, **det)
        if len(ev) == 0 or len(lo) == 0:
            res.append(0.0)
            continue
        i = np.searchsorted(ev, lo, side="left")
        ok = (i < len(ev)) & (ev[np.minimum(i, len(ev) - 1)] <= hi)
        res.append(float(ok.mean()))
    return np.array(res)


def build_sessions(pos_items, bg_stream: np.ndarray | None, snr_db, hop: int, sr=16000,
                   ctx_sec=4.0, seed=0):
    """Embed each test utterance (x, word_s, word_e) into background audio at a given SNR
    ('clean' = no background). Returns the long stream and per-utterance OK frame ranges."""
    rng = np.random.default_rng(seed)
    parts, targets, pos = [], [], 0
    seg_len = int(ctx_sec * sr)
    for x, s, e in pos_items:
        x = x[: seg_len - int(0.5 * sr)]
        e = min(e, len(x))
        seg = np.zeros(seg_len, np.float32)
        off = int(rng.integers(int(0.3 * sr), max(int(0.31 * sr), seg_len - len(x) - int(1.2 * sr))))
        seg[off:off + len(x)] = x
        if snr_db != "clean" and bg_stream is not None and len(bg_stream) > seg_len:
            b0 = int(rng.integers(len(bg_stream) - seg_len))
            bg = bg_stream[b0:b0 + seg_len].astype(np.float32)
            xs = x[s:e] if e > s else x
            p_x = np.mean(xs ** 2) + 1e-10
            p_b = np.mean(bg ** 2) + 1e-10
            seg = seg + bg * np.sqrt(p_x / p_b / 10 ** (float(snr_db) / 10))
        parts.append(seg)
        ws, we = pos + off + s, pos + off + e
        # event must come after the word starts and within 1.2 s after it ends
        targets.append((ws // hop, (we + int(1.2 * sr)) // hop))
        pos += seg_len
    stream = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    peak = np.abs(stream).max() if len(stream) else 1.0
    if peak > 1.0:
        stream = stream / peak
    return stream, targets


def segments_stream(items, sr=16000, seg_sec=3.0):
    """Each clip in its own segment (for per-utterance confusable trigger rates)."""
    seg_len = int(seg_sec * sr)
    parts, bounds, pos = [], [], 0
    for x in items:
        x = x[:seg_len]
        seg = np.zeros(seg_len, np.float32)
        off = (seg_len - len(x)) // 3
        seg[off:off + len(x)] = x
        parts.append(seg)
        bounds.append((pos, pos + seg_len))
        pos += seg_len
    return (np.concatenate(parts) if parts else np.zeros(0, np.float32)), bounds


def score_long(scorer, audio, piece_sec=300.0):
    """Score a long stream piecewise (bounded RAM), with enough left context."""
    hop = scorer.hop
    ctx = int(np.ceil(scorer.window / hop)) * hop
    P = int(piece_sec * 16000) // hop * hop
    out = []
    for start in range(0, len(audio), P):
        a = max(0, start - ctx)
        seg = audio[a:start + P]
        seg = seg.astype(np.float32) / 32768.0 if seg.dtype == np.int16 else seg.astype(np.float32)
        s = scorer.score(seg)
        out.append(s[(start - a) // hop:])
    return np.concatenate(out) if out else np.zeros(0, np.float32)

"""Hard-negative mining: run a trained model over audio that does NOT contain the
wake word, keep every window it (wrongly) gets excited about, and store them in
the `mined_train` pool. The next training run samples them with extra weight.
This loop is what pushes false alarms per hour down.

    python scripts/mine_hard_negatives.py --config configs/default.yaml --ckpt runs/akylai_v1/best.pt
    # also mine from your own long recordings (TV, office, the device in a room):
    python scripts/mine_hard_negatives.py --ckpt runs/akylai_v1/best.pt --extra-dir data/raw/device/ambient --channel 0

!! Only mine from audio where nobody says "Akylai" — otherwise real wake words become negatives.
   Use --save-wavs N to listen to the top N mined windows first.
Only TRAIN-split pools are mined, so validation/test stay honest.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from akylai_wake.audio import f32_to_i16, list_audio, load_audio, save_wav  # noqa: E402
from akylai_wake.model import load_checkpoint  # noqa: E402
from akylai_wake.pools import Pool, PoolWriter  # noqa: E402
from akylai_wake.streaming import TorchScorer, score_long  # noqa: E402


def peaks(scores, thr, min_gap):
    """Local maxima above thr, at least min_gap frames apart (greedy by score)."""
    idx = np.flatnonzero(scores >= thr)
    if len(idx) == 0:
        return []
    order = idx[np.argsort(-scores[idx])]
    taken, keep = np.zeros(len(scores), bool), []
    for t in order:
        if not taken[max(0, t - min_gap):t + min_gap + 1].any():
            keep.append(int(t))
            taken[t] = True
    return sorted(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--thr", type=float, default=0.25, help="keep windows scoring above this")
    ap.add_argument("--roles", nargs="*", default=["speech", "noise", "negative", "confusable"])
    ap.add_argument("--extra-dir", nargs="*", default=[])
    ap.add_argument("--channel", type=int, default=None)
    ap.add_argument("--max-hours", type=float, default=200)
    ap.add_argument("--max-per-source", type=int, default=20000)
    ap.add_argument("--replace", action="store_true", help="drop previously mined windows")
    ap.add_argument("--save-wavs", type=int, default=0, help="also write the top-N windows as wav to listen to")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = Path(cfg["paths"]["prepared"])
    sr = cfg["sample_rate"]
    W, hop = int(cfg["window_sec"] * sr), int(cfg["hop_sec"] * sr)
    model, _ = load_checkpoint(args.ckpt, args.device)
    sc = TorchScorer(model, W, hop, args.device)

    streams = []
    for r in args.roles:
        P = Pool(root, r, "train")
        if len(P):
            streams.append((f"pool:{r}", P.concat(args.max_hours * 3600 / len(args.roles), seed=5)))
    for d in args.extra_dir:
        parts = [(np.clip(load_audio(f, channel=args.channel), -1, 1) * 32767).astype(np.int16)
                 for f in list_audio(d)]
        if parts:
            streams.append((f"dir:{Path(d).name}", np.concatenate(parts)))

    found = []   # (score, source, window int16)
    for name, audio in streams:
        s = score_long(sc, audio)
        pk = peaks(s, args.thr, min_gap=int(1.0 / cfg["hop_sec"]))[: args.max_per_source]
        hours = len(audio) / sr / 3600
        for t in pk:
            end = (t + 1) * hop
            win = audio[max(0, end - W):end]
            if len(win) < W:
                win = np.concatenate([np.zeros(W - len(win), np.int16), win])
            found.append((float(s[t]), name, win))
        print(f"{name:<28} {hours:7.2f} h  -> {len(pk):6d} windows >= {args.thr}  "
              f"({len(pk) / max(hours, 1e-9):.1f}/h)")

    old = Pool(root, "mined", "train")
    keep_old = [] if args.replace else [old.get(i) for i in range(len(old))]
    old._mm = None   # release the memmap before rewriting the file (required on Windows)
    del old
    import gc
    gc.collect()
    w = PoolWriter(root, "mined", "train")
    for x in keep_old:
        w.add(x, source="previous")
    for sc_, name, win in found:
        w.add(win, source=name, score=sc_)
    w.close()
    print(f"mined_train pool: {len(keep_old)} previous + {len(found)} new = {len(w)} windows")
    if args.save_wavs and found:
        outd = Path(cfg["paths"]["runs"]) / "mined_preview"
        for k, (s_, name, win) in enumerate(sorted(found, key=lambda z: -z[0])[: args.save_wavs]):
            save_wav(outd / f"{k:04d}_{s_:.3f}_{name.replace(':', '_')}.wav", win.astype(np.float32) / 32768)
        print(f"top {args.save_wavs} windows written to {outd} — listen for real 'Akylai's before retraining!")
    print("next: python scripts/train.py --run <new_run> --init", args.ckpt, "--steps 15000")


if __name__ == "__main__":
    main()

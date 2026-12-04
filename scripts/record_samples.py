"""Record real voices — the single most valuable data for this task.

    pip install sounddevice
    # one speaker: 30 x "Акылай" + 2 takes of every confusable word
    python scripts/record_samples.py --speaker aida_f25 --takes 30 --conf-takes 2
    # 30 minutes of room audio WITHOUT the wake word (TV, talking, kitchen…)
    python scripts/record_samples.py --speaker office1 --mode ambient --minutes 30

Files go where configs/default.yaml expects them:
    data/raw/real/akylai/<speaker>/akylai_<tag>-<n>.wav
    data/raw/real/confusable/<speaker>/<word>_<n>.wav
    data/raw/real/ambient/<speaker>/ambient_<n>.wav
One folder per speaker lets prepare_data.py keep each person in ONE split, so the test
set measures how the model does on voices it never heard.

Tips: vary distance (0.5 m / 2 m / 4 m), volume, speed and intonation ("Акылай!", "Акылай?").
Record on the device's own microphone if you can (--channels 6 --channel 0 for the array).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

SR = 16000


def beep(sd, f=880, d=0.12):
    t = np.arange(int(SR * d)) / SR
    sd.play((0.2 * np.sin(2 * np.pi * f * t)).astype(np.float32), SR)
    sd.wait()


def record(sd, seconds, args):
    x = sd.rec(int(seconds * SR), samplerate=SR, channels=args.channels, dtype="float32", device=args.device)
    sd.wait()
    return x[:, args.channel]


def take_loop(sd, prompt, path: Path, args):
    import soundfile as sf
    while True:
        input(f"\n  say: «{prompt}»   [Enter to record {args.seconds:.1f}s]")
        beep(sd)
        x = record(sd, args.seconds, args)
        peak = float(np.abs(x).max())
        warn = "  !! too quiet" if peak < 0.02 else "  !! CLIPPING" if peak > 0.98 else ""
        print(f"  peak {peak:.2f}{warn}")
        a = input("  [Enter]=keep  r=redo  s=skip > ").strip().lower()
        if a == "r":
            continue
        if a == "s":
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, x, SR, subtype="PCM_16")
        return


def load_words(path):
    return [ln.strip() for ln in open(path, encoding="utf-8")
            if ln.strip() and not ln.lstrip().startswith("#")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", required=True, help="unique id, e.g. name_gender_age")
    ap.add_argument("--mode", choices=["both", "wake", "confusable", "ambient"], default="both")
    ap.add_argument("--takes", type=int, default=30)
    ap.add_argument("--conf-takes", type=int, default=2)
    ap.add_argument("--tag", default="near", help="condition tag in file names: near/far/noisy/...")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--words", default="configs/confusables.txt")
    ap.add_argument("--root", default="data/raw/real")
    ap.add_argument("--device", default=None)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--channel", type=int, default=0)
    args = ap.parse_args()
    import sounddevice as sd
    import soundfile as sf

    root = Path(args.root)
    if args.mode == "ambient":
        out = root / "ambient" / args.speaker
        out.mkdir(parents=True, exist_ok=True)
        print(f"recording {args.minutes} min of ambient audio in 60 s files — nobody should say 'Акылай'!")
        for k in range(int(np.ceil(args.minutes))):
            x = record(sd, 60, args)
            sf.write(out / f"ambient_{time.strftime('%Y%m%d_%H%M%S')}_{k:03d}.wav", x, SR, subtype="PCM_16")
            print(f"  minute {k + 1} saved")
        return
    if args.mode in ("both", "wake"):
        d = root / "akylai" / args.speaker
        start = len(list(d.glob("*.wav"))) if d.exists() else 0
        print(f"\n== {args.takes} takes of «Акылай» (vary loudness, speed, intonation) ==")
        for n in range(args.takes):
            print(f"\n[{n + 1}/{args.takes}]", end="")
            take_loop(sd, "Акылай", d / f"akylai_{args.tag}-{start + n:03d}.wav", args)
    if args.mode in ("both", "confusable"):
        words = load_words(args.words)
        d = root / "confusable" / args.speaker
        print(f"\n== {len(words)} similar words x {args.conf_takes} (say them naturally) ==")
        for w in words:
            for n in range(args.conf_takes):
                fname = w.replace(" ", "-").replace("_", "-")
                take_loop(sd, w, d / f"{fname}_{args.tag}-{n:02d}.wav", args)
    print("\ndone. Re-run scripts/prepare_data.py to include the new recordings.")


if __name__ == "__main__":
    sys.exit(main())

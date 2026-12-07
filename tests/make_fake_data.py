"""Generate a tiny FAKE dataset with the same layout as the real one, so the whole
pipeline (prepare -> train -> mine -> evaluate -> export -> runtime) can be smoke-tested
in minutes on CPU. "Words" are sequences of synthetic vowel-like syllables:

    wake word   = syllables [0, 1, 2]          ("а-кы-лай")
    confusables = [5, 1, 2], [3, 2], [7, 8, 2] (share the "-лай" ending, like кулай/алтынай)
    speech      = random syllable strings

    python tests/make_fake_data.py --out tests/fake
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
FORMANTS = [(700, 1200), (300, 2200), (500, 900), (400, 1900), (650, 1700), (350, 800),
            (750, 1400), (450, 2400), (550, 1100), (320, 1500), (600, 2000), (280, 900)]
WAKE = [0, 1, 2]
CONFUSABLES = [[5, 1, 2], [3, 2], [7, 8, 2], [0, 4], [0, 1, 9]]


def syllable(k, f0, scale, rng):
    dur = rng.uniform(0.14, 0.24)
    n = int(dur * SR)
    t = np.arange(n) / SR
    f1, f2 = FORMANTS[k]
    f1, f2 = f1 * scale, f2 * scale
    contour = f0 * (1 + rng.uniform(-0.08, 0.08) * t / dur)
    phase = 2 * np.pi * np.cumsum(contour) / SR
    y = np.zeros(n)
    for h in range(1, int(4000 / f0)):
        fh = h * f0
        amp = np.exp(-((fh - f1) / 120) ** 2) + 0.6 * np.exp(-((fh - f2) / 180) ** 2) + 0.02
        y += amp * np.sin(h * phase)
    env = np.minimum(1, np.minimum(t / 0.02, (dur - t) / 0.03))
    return (y * env).astype(np.float32)


def word(seq, spk, rng):
    f0, scale = spk
    parts = []
    for k in seq:
        parts.append(syllable(k, f0 * rng.uniform(0.95, 1.05), scale, rng))
        parts.append(np.zeros(int(rng.uniform(0.01, 0.05) * SR), np.float32))
    w = np.concatenate(parts)
    return w / (np.abs(w).max() + 1e-9) * rng.uniform(0.3, 0.9)


def speaker(rng):
    return (rng.uniform(90, 260), rng.uniform(0.85, 1.2))


def clip_with_word(seq, spk, rng):
    pre = np.zeros(int(rng.uniform(0.1, 0.5) * SR), np.float32)
    w = word(seq, spk, rng)
    post = np.zeros(int(rng.uniform(0.05, 0.3) * SR), np.float32)
    x = np.concatenate([pre, w, post])
    x += rng.standard_normal(len(x)).astype(np.float32) * 0.003
    return x, len(pre), len(pre) + len(w)


def speech(seconds, rng):
    out, spk = [], speaker(rng)
    total = 0
    while total < seconds * SR:
        if rng.random() < 0.05:
            spk = speaker(rng)
        seq = list(rng.integers(0, len(FORMANTS), rng.integers(1, 5)))
        if seq[:3] == WAKE:
            seq[0] = 4
        w = word(seq, spk, rng)
        gap = np.zeros(int(rng.uniform(0.05, 0.4) * SR), np.float32)
        out += [w, gap]
        total += len(w) + len(gap)
    return np.concatenate(out) * 0.5


def wav_bytes(x):
    b = io.BytesIO()
    sf.write(b, x, SR, format="WAV", subtype="PCM_16")
    return b.getvalue()


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/fake")
    ap.add_argument("--n", type=int, default=800)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(0)
    rows = {k: [] for k in ["audio", "label", "vad_segments_count", "vad_failed_status", "duration_ms",
                            "wake_word_start_ms", "wake_word_end_ms", "wake_word_duration_ms"]}
    for i in range(a.n):
        spk = speaker(rng)
        if i % 2 == 0:
            x, s, e = clip_with_word(WAKE, spk, rng)
            lab = 1
        else:
            seq = list(rng.integers(0, len(FORMANTS), rng.integers(1, 4)))
            if seq[:3] == WAKE:
                seq[0] = 6
            x, s, e = clip_with_word(seq, spk, rng)
            lab = 0
        rows["audio"].append({"bytes": wav_bytes(x), "path": f"{i}.wav"})
        rows["label"].append(lab)
        rows["vad_segments_count"].append(1)
        rows["vad_failed_status"].append("false")
        rows["duration_ms"].append(int(len(x) / 16))
        rows["wake_word_start_ms"].append(int(s / 16))
        rows["wake_word_end_ms"].append(int(e / 16) + 60)   # slightly loose, like real labels
        rows["wake_word_duration_ms"].append(int((e - s) / 16))
    p = out / "hf" / "data"
    p.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows), p / "train-00000-of-00001.parquet")

    for spk_i in range(12):
        spk = speaker(rng)
        for j in range(25):
            seq = CONFUSABLES[j % len(CONFUSABLES)]
            x, _, _ = clip_with_word(seq, spk, rng)
            d = out / "confusable" / f"spk{spk_i:02d}"
            d.mkdir(parents=True, exist_ok=True)
            sf.write(d / f"c{j:03d}.wav", x, SR)
    for i in range(24):
        d = out / "speech"
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / f"s{i:02d}.wav", speech(30, rng), SR)
    for i in range(8):
        n = 30 * SR
        white = rng.standard_normal(n)
        brown = np.cumsum(white)
        brown = brown - np.convolve(brown, np.ones(400) / 400, "same")
        hum = np.sin(2 * np.pi * rng.uniform(50, 120) * np.arange(n) / SR)
        x = [white * 0.1, brown / (np.abs(brown).max() + 1e-9) * 0.3, hum * 0.2][i % 3]
        d = out / "noise"
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / f"n{i:02d}.wav", x.astype(np.float32), SR)
    # "device" test recordings: 6-channel files, ch0 = muffled processed beam
    from scipy.signal import butter, sosfilt
    sos = butter(3, 3800, "low", fs=SR, output="sos")
    for i in range(30):
        x, _, _ = clip_with_word(WAKE, speaker(rng), rng)
        x = sosfilt(sos, x).astype(np.float32)
        mc = np.stack([x] + [x * 0.3 + rng.standard_normal(len(x)).astype(np.float32) * 0.01] * 4
                      + [np.zeros_like(x)], axis=1)
        d = out / "device_akylai"
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / f"d{i:02d}.wav", mc, SR)
    print(f"fake data written to {out}")


if __name__ == "__main__":
    sys.exit(main())

"""Generate synthetic "Акылай" and confusable words with TTS.

Synthetic audio goes to TRAIN only (the config sends it there) — the model is always
judged on real voices.

Backends
  mms   facebook/mms-tts-kir (open Kyrgyz VITS, runs fine on an RTX 4060). One base
        voice; variety comes from random noise/duration/speaking-rate settings plus
        the speed/pitch/EQ augmentation at training time. Licence: CC-BY-NC 4.0 —
        fine for internal R&D, check before shipping a product trained on it.
  http  akylai.com (or any) TTS API. The request format below is a TEMPLATE — fill it
        in from the API docs your managers give you (URL, auth header, JSON fields,
        voice ids). It has not been tested against the real API.

    python scripts/synth_tts.py --backend mms --n-pos 3000 --n-conf-per-word 60
    set AKYLAI_API_KEY=...   (PowerShell: $env:AKYLAI_API_KEY="...")
    python scripts/synth_tts.py --backend http --url https://<api>/tts --voices v1 v2 v3 --n-pos 2000

Many different VOICES matter more than many samples per voice. If the API offers voice
cloning, clone 50-200 different real speakers (e.g. Common Voice Kyrgyz clips).
The open model nineninesix/akylai (MOSS-TTS fine-tune, Kyrgyz, voice cloning,
Apache-2.0) is another option for many voices if it fits your GPU.
"""
from __future__ import annotations

import argparse
import base64
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from akylai_wake.audio import load_audio_bytes, resample, save_wav  # noqa: E402

POSITIVE_TEXTS = ["Акылай", "Акылай!", "Акылай?", "Акылай.", "акылай", "Акылай,", "Акылаай!"]


class MMS:
    def __init__(self, device):
        import torch
        from transformers import AutoTokenizer, VitsModel
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained("facebook/mms-tts-kir")
        self.model = VitsModel.from_pretrained("facebook/mms-tts-kir").to(device).eval()
        self.device = device
        self.sr = self.model.config.sampling_rate
        self.uroman = None
        if getattr(self.tok, "is_uroman", False):
            import uroman  # pip install uroman
            self.uroman = uroman.Uroman()

    def __call__(self, text, rng, voice=None):
        if self.uroman:
            text = self.uroman.romanize_string(text)
        self.model.noise_scale = float(rng.uniform(0.3, 0.9))
        self.model.noise_scale_duration = float(rng.uniform(0.4, 1.0))
        self.model.speaking_rate = float(rng.uniform(0.8, 1.25))
        self.torch.manual_seed(int(rng.integers(2**31)))
        inp = self.tok(text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            w = self.model(**inp).waveform[0].float().cpu().numpy()
        return resample(w, self.sr, 16000)


class HTTP:
    """TEMPLATE — adapt to the real API. Expected: POST JSON -> audio bytes (or JSON with base64 audio)."""

    def __init__(self, url, voices):
        import requests
        self.s = requests.Session()
        key = os.environ.get("AKYLAI_API_KEY", "")
        self.s.headers.update({"Authorization": f"Bearer {key}"})
        self.url, self.voices = url, voices or [None]

    def __call__(self, text, rng, voice=None):
        voice = voice or self.voices[int(rng.integers(len(self.voices)))]
        body = {"text": text, "language": "ky", "speed": round(float(rng.uniform(0.85, 1.15)), 2)}
        if voice:
            body["voice"] = voice
        r = self.s.post(self.url, json=body, timeout=60)
        r.raise_for_status()
        if r.headers.get("content-type", "").startswith("application/json"):
            j = r.json()
            data = base64.b64decode(j.get("audio") or j.get("audio_base64") or j["data"])
        else:
            data = r.content
        return load_audio_bytes(data)


def load_words(path):
    return [ln.strip() for ln in open(path, encoding="utf-8")
            if ln.strip() and not ln.lstrip().startswith("#")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mms", "http"], default="mms")
    ap.add_argument("--url", default=None)
    ap.add_argument("--voices", nargs="*", default=[])
    ap.add_argument("--n-pos", type=int, default=3000)
    ap.add_argument("--n-conf-per-word", type=int, default=60)
    ap.add_argument("--words", default="configs/confusables.txt")
    ap.add_argument("--out", default="data/raw/synth")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    tts = MMS(args.device) if args.backend == "mms" else HTTP(args.url, args.voices)
    tag = args.backend
    out = Path(args.out)
    jobs = [("positive", POSITIVE_TEXTS[i % len(POSITIVE_TEXTS)], f"akylai_{tag}_{i:05d}") for i in range(args.n_pos)]
    for w in load_words(args.words):
        safe = w.replace(" ", "-").replace("_", "-")
        jobs += [("confusable", w, f"{safe}_{tag}-{k:03d}") for k in range(args.n_conf_per_word)]
    done = 0
    for role, text, name in jobs:
        p = out / role / f"{name}.wav"
        if p.exists():
            continue
        try:
            x = tts(text, rng)
        except Exception as e:  # keep going; print a few errors
            print(f"  failed «{text}»: {e}")
            continue
        if len(x) < 1600:
            continue
        x = x / (np.abs(x).max() + 1e-9) * 0.8
        save_wav(p, np.concatenate([np.zeros(1600, np.float32), x, np.zeros(1600, np.float32)]))
        done += 1
        if done % 200 == 0:
            print(f"  {done}/{len(jobs)}")
    print(f"wrote {done} files under {out}. Listen to ~20 of them before training!")


if __name__ == "__main__":
    main()

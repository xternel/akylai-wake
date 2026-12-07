"""Batched GPU augmentation: background mixing at random SNR, room reverb,
mic/speaker colouring (EQ), level, clipping, mic self-noise.
All per-example random, fully vectorised."""
from __future__ import annotations

import math

import numpy as np
import torch


def _u(shape, lo, hi, dev):
    return torch.rand(shape, device=dev) * (hi - lo) + lo


def _rms(x):
    return x.pow(2).mean(dim=-1, keepdim=True).add(1e-10).sqrt()


def synthetic_rirs(n: int, sr: int = 16000, seed: int = 0) -> torch.Tensor:
    """Exponentially decaying noise RIRs (RT60 0.15-0.9 s) — used if no RIR pool exists."""
    rng = np.random.default_rng(seed)
    L = int(0.6 * sr)
    out = np.zeros((n, L), np.float32)
    t = np.arange(L) / sr
    for i in range(n):
        rt60 = rng.uniform(0.15, 0.9)
        env = np.exp(-6.9 * t / rt60)
        h = rng.standard_normal(L) * env
        h[0] = 1.0 / rng.uniform(0.15, 0.6)   # direct path vs reverb ratio
        out[i] = h / np.abs(h).max()
    return torch.from_numpy(out)


class GPUAugment:
    def __init__(self, cfg: dict, rirs: torch.Tensor | None, device):
        self.a = cfg["augment"]
        self.sr = cfg["sample_rate"]
        self.dev = device
        if rirs is None or len(rirs) == 0:
            rirs = synthetic_rirs(400, self.sr)
        self.rirs = rirs.to(device)

    def reverb(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask.sum() == 0:
            return x
        B, N = x.shape
        idx = torch.randint(0, len(self.rirs), (B,), device=self.dev)
        h = self.rirs[idx]
        L = h.shape[1]
        n = 1 << math.ceil(math.log2(N + L))
        y = torch.fft.irfft(torch.fft.rfft(x, n) * torch.fft.rfft(h, n), n)[:, :N]
        # keep loudness comparable (the level stage re-normalises anyway)
        y = y * (_rms(x) / _rms(y))
        return torch.where(mask[:, None], y, x)

    def eq(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask.sum() == 0:
            return x
        B, N = x.shape
        a = self.a
        X = torch.fft.rfft(x)
        f = torch.linspace(0, self.sr / 2, X.shape[1], device=self.dev)[None, :]
        lp = _u((B, 1), *a["eq_lowpass_hz"], self.dev)
        order = torch.randint(1, 5, (B, 1), device=self.dev).float()
        hp = _u((B, 1), *a["eq_highpass_hz"], self.dev)
        g_lp = 1.0 / torch.sqrt(1 + (f / lp) ** (2 * order))
        g_hp = 1.0 / torch.sqrt(1 + (hp / f.clamp(min=1.0)) ** 4)
        pc = _u((B, 1), *a["eq_peak_hz"], self.dev)
        pdb = _u((B, 1), *a["eq_peak_db"], self.dev)
        bw = _u((B, 1), 0.25, 0.8, self.dev)                     # octaves (std)
        oct_dist = torch.log2(f.clamp(min=1.0) / pc)
        g_pk = 10 ** (pdb * torch.exp(-0.5 * (oct_dist / bw) ** 2) / 20)
        G = g_lp * g_hp * g_pk
        y = torch.fft.irfft(X * G, N)
        return torch.where(mask[:, None], y, x)

    def __call__(self, x16, bg16, bg2_16, has_bg, has_bg2, labels):
        a, dev = self.a, self.dev
        x = x16.to(dev, non_blocking=True).float() / 32768.0
        bg = bg16.to(dev, non_blocking=True).float() / 32768.0
        bg2 = bg2_16.to(dev, non_blocking=True).float() / 32768.0
        has_bg = has_bg.to(dev).bool()
        has_bg2 = has_bg2.to(dev).bool()
        B = x.shape[0]

        x = self.reverb(x, torch.rand(B, device=dev) < a["p_rir"])
        bg = self.reverb(bg, torch.rand(B, device=dev) < a["p_rir"] * 0.5)

        # background at random SNR (relative to the target's RMS; silent targets get bg at its own level)
        use_bg = has_bg & (torch.rand(B, device=dev) < a["p_background"])
        snr = _u((B, 1), *a["snr_db"], dev)
        tr, br = _rms(x), _rms(bg)
        silent = tr < 1e-4
        scale = torch.where(silent, torch.ones_like(tr), tr / br / (10 ** (snr / 20)))
        x = x + bg * scale * use_bg[:, None]
        use_bg2 = has_bg2 & (torch.rand(B, device=dev) < a["p_second_background"])
        snr2 = _u((B, 1), 5, 25, dev)
        scale2 = torch.where(silent, torch.full_like(tr, 0.5), _rms(x) / _rms(bg2) / (10 ** (snr2 / 20)))
        x = x + bg2 * scale2 * use_bg2[:, None]

        x = self.eq(x, torch.rand(B, device=dev) < a["p_eq"])

        # final level: random RMS in dBFS
        lvl = _u((B, 1), *a["level_dbfs"], dev)
        cur = _rms(x)
        x = torch.where(cur > 1e-5, x * (10 ** (lvl / 20)) / cur, x)

        floor = torch.rand(B, 1, device=dev) < a["p_floor_noise"]
        fl_db = _u((B, 1), -75, -50, dev)
        x = x + torch.randn_like(x) * (10 ** (fl_db / 20)) * floor

        clip = torch.rand(B, 1, device=dev) < a["p_clip"]
        thr = _u((B, 1), 0.05, 0.3, dev)
        x = torch.where(clip, torch.clamp(x, -thr, thr) / thr * 0.5, x)
        return x.clamp(-1, 1)

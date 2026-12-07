"""Model: exportable log-mel front-end + BC-ResNet (Kim et al., 2021, "Broadcasted
Residual Learning for Efficient Keyword Spotting").

The front-end is plain conv1d/matmul ops, so the ONNX file takes RAW AUDIO and
gives a probability — the device needs no feature code that could drift from
training. There is deliberately NO loudness normalisation (the old model scaled
every window to a fixed energy, which turns quiet room noise into "speech").
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def mel_filterbank(n_fft: int, n_mels: int, sr: int, fmin: float, fmax: float) -> np.ndarray:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0, sr / 2, n_bins)
    mpts = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mpts)
    fb = np.zeros((n_mels, n_bins), np.float32)
    for m in range(n_mels):
        lo, c, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (freqs - lo) / (c - lo)
        down = (hi - freqs) / (hi - c)
        fb[m] = np.maximum(0, np.minimum(up, down))
    return fb


class LogMel(nn.Module):
    def __init__(self, sr=16000, n_fft=512, win=400, hop=160, n_mels=40, fmin=60.0, fmax=7600.0):
        super().__init__()
        self.hop, self.win = hop, win
        n_bins = n_fft // 2 + 1
        t = np.arange(win)
        window = 0.5 - 0.5 * np.cos(2 * np.pi * t / win)  # periodic Hann
        k = np.arange(n_bins)[:, None]
        ang = 2 * np.pi * k * t[None, :] / n_fft
        real = (np.cos(ang) * window)[:, None, :]
        imag = (-np.sin(ang) * window)[:, None, :]
        self.register_buffer("dft", torch.from_numpy(np.concatenate([real, imag], 0)).float())
        self.register_buffer("mel", torch.from_numpy(mel_filterbank(n_fft, n_mels, sr, fmin, fmax)))
        self.n_bins = n_bins

    def forward(self, audio: torch.Tensor) -> torch.Tensor:  # (B, N) -> (B, n_mels, T)
        x = audio.unsqueeze(1)
        spec = F.conv1d(x, self.dft, stride=self.hop)            # (B, 2*bins, T)
        re, im = spec[:, : self.n_bins], spec[:, self.n_bins:]
        power = re * re + im * im
        mel = torch.matmul(self.mel, power)                       # (B, n_mels, T)
        return (torch.log(mel + 1e-6) + 4.0) / 4.0                # roughly zero-centred


class BCBlock(nn.Module):
    def __init__(self, cin, cout, fstride=1, dilation=1, dropout=0.1):
        super().__init__()
        self.transition = cin != cout
        if self.transition:
            self.pre = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())
        self.f2 = nn.Sequential(
            nn.Conv2d(cout, cout, (3, 1), stride=(fstride, 1), padding=(1, 0), groups=cout, bias=False),
            nn.BatchNorm2d(cout))
        self.f1 = nn.Sequential(
            nn.Conv2d(cout, cout, (1, 3), padding=(0, dilation), dilation=(1, dilation), groups=cout, bias=False),
            nn.BatchNorm2d(cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 1, bias=False), nn.Dropout2d(dropout))
        self.residual = (not self.transition) and fstride == 1

    def forward(self, x):
        if self.transition:
            x = self.pre(x)
        x2 = self.f2(x)
        x1 = self.f1(x2.mean(dim=2, keepdim=True))
        out = x2 + x1
        if self.residual:
            out = out + x
        return F.relu(out)


class BCResNet(nn.Module):
    def __init__(self, width: int = 4, n_mels: int = 40, dropout: float = 0.1):
        super().__init__()
        c = [16 * width, 8 * width, 12 * width, 16 * width, 20 * width]
        self.stem = nn.Sequential(nn.Conv2d(1, c[0], 5, stride=(2, 1), padding=2, bias=False),
                                  nn.BatchNorm2d(c[0]), nn.ReLU())
        cfg = [(c[1], 2, 1, 1), (c[2], 2, 2, 2), (c[3], 4, 2, 4), (c[4], 4, 1, 8)]
        blocks, cin = [], c[0]
        for cout, n, fstride, dil in cfg:
            for i in range(n):
                blocks.append(BCBlock(cin, cout, fstride if i == 0 else 1, dil, dropout))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        f = math.ceil(n_mels / 2)
        f = math.ceil(f / 2)
        f = math.ceil(f / 2)
        self.head = nn.Sequential(
            nn.Conv2d(cin, cin, (f, 5), padding=(0, 2), groups=cin, bias=False),
            nn.Conv2d(cin, 32 * width, 1, bias=False), nn.BatchNorm2d(32 * width), nn.ReLU())
        self.out = nn.Linear(32 * width, 1)

    def forward(self, feats):  # (B, F, T)
        x = self.stem(feats.unsqueeze(1))
        x = self.blocks(x)
        x = self.head(x)                    # (B, C, 1, T')
        x = x.mean(dim=(2, 3))
        return self.out(x).squeeze(-1)      # logits (B,)


def spec_augment(feats, n_time, w_time, n_freq, w_freq):
    B, Fq, T = feats.shape
    dev = feats.device
    mask = torch.ones_like(feats)
    ar_t = torch.arange(T, device=dev)[None, None, :]
    ar_f = torch.arange(Fq, device=dev)[None, :, None]
    for _ in range(n_time):
        w = torch.randint(0, w_time + 1, (B, 1, 1), device=dev)
        s = (torch.rand(B, 1, 1, device=dev) * (T - w)).long()
        mask = mask * ~((ar_t >= s) & (ar_t < s + w))
    for _ in range(n_freq):
        w = torch.randint(0, w_freq + 1, (B, 1, 1), device=dev)
        s = (torch.rand(B, 1, 1, device=dev) * (Fq - w)).long()
        mask = mask * ~((ar_f >= s) & (ar_f < s + w))
    fill = feats.mean(dim=(1, 2), keepdim=True)
    return feats * mask + fill * (1 - mask)


class WakeModel(nn.Module):
    """raw audio (B, N) -> logit (B,). `probs()` / ONNX export give sigmoid probabilities."""

    def __init__(self, width=4, n_mels=40, dropout=0.1, sr=16000):
        super().__init__()
        self.frontend = LogMel(sr=sr, n_mels=n_mels)
        self.net = BCResNet(width, n_mels, dropout)
        self.specaug = None

    def forward(self, audio):
        feats = self.frontend(audio)
        if self.training and self.specaug is not None:
            feats = spec_augment(feats, *self.specaug)
        return self.net(feats)


class ProbWrapper(nn.Module):
    def __init__(self, m: WakeModel):
        super().__init__()
        self.m = m

    def forward(self, audio):
        return torch.sigmoid(self.m(audio))


def build_model(cfg: dict) -> WakeModel:
    mc = cfg["model"]
    m = WakeModel(mc["width"], mc["n_mels"], mc.get("dropout", 0.1), cfg["sample_rate"])
    a = cfg.get("augment", {})
    m.specaug = (a.get("specaug_time_masks", 2), a.get("specaug_time_width", 8),
                 a.get("specaug_freq_masks", 2), a.get("specaug_freq_width", 5))
    return m


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build_model(ck["config"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck

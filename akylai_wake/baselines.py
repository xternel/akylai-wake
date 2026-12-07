"""Scorers for models to compare against, on the same benchmark:

  OldCRNNScorer  — KAIRI's previous model (Akylai_SS_GRun_client, branch `device`,
                   wake_model/model.py + akylay_kws_V_*.pth). Re-implemented exactly:
                   13x1280-sample window, energy normalisation to 7, log-mel(40), CRNN+attention.
  OWWScorer      — an openWakeWord .onnx (e.g. thezholdoshbekov/openww-AkylAi akylai_real.onnx).
  OnnxScorer     — our exported ONNX file (raw audio in, probability out).

All return one score per 1280-sample hop, aligned with streaming.TorchScorer.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .model import mel_filterbank


class _Attention(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.energy = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))

    def forward(self, x):
        a = torch.softmax(self.energy(x), dim=-2)
        return (x * a).sum(dim=-2)


class _OldCRNN(nn.Module):
    def __init__(self, n_mels=40, ch=8, k=(5, 20), s=(2, 8), hidden=32, layers=2):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, ch, k, stride=s), nn.Flatten(1, 2))
        fo = (n_mels - k[0]) // s[0] + 1
        self.gru = nn.GRU(fo * ch, hidden, layers, dropout=0.1, batch_first=True)
        self.attention = _Attention(hidden)
        self.classifier = nn.Linear(hidden, 2)

    def forward(self, mel):
        x = self.conv(mel.unsqueeze(1)).transpose(-1, -2)
        x, _ = self.gru(x)
        return self.classifier(self.attention(x))


class _TorchaudioLikeMel(nn.Module):
    """torchaudio.transforms.MelSpectrogram(16000, n_fft=400, win=400, hop=160, n_mels=40) replica."""

    def __init__(self):
        super().__init__()
        self.register_buffer("win", torch.hann_window(400))
        self.register_buffer("fb", torch.from_numpy(mel_filterbank(400, 40, 16000, 0.0, 8000.0)))

    def forward(self, x):
        spec = torch.stft(x, 400, 160, 400, self.win, center=True, pad_mode="reflect",
                          return_complex=True).abs().pow(2)
        return torch.matmul(self.fb, spec)


class OldCRNNScorer:
    name = "old_crnn"

    def __init__(self, ckpt_path, device="cpu", batch=256):
        self.model = _OldCRNN()
        self.model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        self.model.eval().to(device)
        try:
            import torchaudio
            self.mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=400, win_length=400,
                                                            hop_length=160, n_mels=40).to(device)
        except Exception:
            self.mel = _TorchaudioLikeMel().to(device)
        self.window, self.hop, self.device, self.batch = 13 * 1280, 1280, device, batch

    @torch.no_grad()
    def score(self, audio):
        x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        padded = torch.cat([torch.zeros(self.window), x])
        if len(x) < self.hop:
            return np.zeros(0, np.float32)
        wins = padded[self.hop:].unfold(0, self.window, self.hop)
        out = []
        for i in range(0, len(wins), self.batch):
            b = wins[i:i + self.batch].to(self.device)
            alpha = 7.0 / b.norm(dim=1, keepdim=True).clamp(min=1e-8)   # their energy normalisation
            b = (b * alpha).clamp(-1, 1)
            mel = torch.log(self.mel(b).clamp(min=1e-9, max=1e9))
            out.append(F.softmax(self.model(mel), dim=-1)[:, 1].cpu())
        return torch.cat(out).numpy()


class OWWScorer:
    name = "openwakeword"

    def __init__(self, model_path):
        from openwakeword.model import Model  # pip install openwakeword
        self.m = Model(wakeword_models=[model_path], inference_framework="onnx")
        self.key = list(self.m.models.keys())[0]
        self.window, self.hop = 16 * 1280, 1280

    def score(self, audio):
        self.m.reset()
        x = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        n = len(x) // self.hop
        out = np.zeros(n, np.float32)
        for k in range(n):
            out[k] = self.m.predict(x[k * self.hop:(k + 1) * self.hop])[self.key]
        return out


class OnnxScorer:
    name = "onnx"

    def __init__(self, path, batch=256, providers=None):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=providers or ort.get_available_providers())
        self.inp = self.sess.get_inputs()[0].name
        self.window = int(self.sess.get_inputs()[0].shape[1])
        self.hop, self.batch = 1280, batch

    def score(self, audio):
        x = np.concatenate([np.zeros(self.window, np.float32), audio.astype(np.float32)])
        n = (len(audio)) // self.hop
        if n <= 0:
            return np.zeros(0, np.float32)
        idx = (np.arange(n) + 1) * self.hop
        out = []
        for i in range(0, n, self.batch):
            b = np.stack([x[t:t + self.window] for t in idx[i:i + self.batch]])
            out.append(self.sess.run(None, {self.inp: b})[0].reshape(-1))
        return np.concatenate(out)

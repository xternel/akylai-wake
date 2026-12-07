"""On-device wake-word detector. Needs only numpy + onnxruntime (no torch).

    from detector import WakeWordDetector
    det = WakeWordDetector("akylai.onnx")          # reads akylai.json for threshold etc.
    while True:
        chunk = stream.read(1280)                   # float32 or int16, any length works
        if det.process(chunk):
            start_recording_scenario()

Drop-in for the old client (Akylai_SS_GRun_client/app.py): replace the
`get_proba(waveform)` / THRESHOLD_WW / HOLD_COUNT logic with `det.process(chunk)`
called on EVERY chunk. VAD gating before it is optional (saves CPU, may cut word onsets).
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort


class WakeWordDetector:
    def __init__(self, model_path: str, threshold: float | None = None, min_consecutive: int | None = None,
                 refractory_sec: float | None = None, num_threads: int = 1):
        meta_p = Path(model_path).with_suffix(".json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.window = int(meta.get("window_samples", self.sess.get_inputs()[0].shape[1]))
        self.hop = int(meta.get("hop_samples", 1280))
        self.threshold = threshold if threshold is not None else float(meta.get("threshold", 0.5))
        self.min_consecutive = min_consecutive or int(meta.get("min_consecutive", 2))
        refr = refractory_sec if refractory_sec is not None else float(meta.get("refractory_sec", 2.0))
        self.refractory_hops = int(round(refr * 16000 / self.hop))
        self.reset()

    def reset(self):
        self.buf = np.zeros(self.window, np.float32)
        self.pending = np.zeros(0, np.float32)
        self.above = 0
        self.cooldown = 0
        self.scores = deque(maxlen=100)

    def score_window(self, window: np.ndarray) -> float:
        return float(self.sess.run(None, {self.inp: window[None].astype(np.float32)})[0].reshape(-1)[0])

    def process(self, chunk) -> bool:
        """Feed audio (16 kHz mono). Returns True if the wake word fired in this chunk."""
        x = np.asarray(chunk)
        if x.dtype == np.int16:
            x = x.astype(np.float32) / 32768.0
        elif x.dtype != np.float32:
            x = x.astype(np.float32)
        self.pending = np.concatenate([self.pending, x])
        fired = False
        while len(self.pending) >= self.hop:
            step, self.pending = self.pending[: self.hop], self.pending[self.hop:]
            self.buf = np.concatenate([self.buf[self.hop:], step])
            s = self.score_window(self.buf)
            self.scores.append(s)
            if self.cooldown > 0:
                self.cooldown -= 1
                self.above = 0
                continue
            self.above = self.above + 1 if s >= self.threshold else 0
            if self.above >= self.min_consecutive:
                fired = True
                self.above = 0
                self.cooldown = self.refractory_hops
        return fired

    @property
    def last_score(self) -> float:
        return self.scores[-1] if self.scores else 0.0

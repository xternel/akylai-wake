"""Audio I/O helpers: loading, resampling, int16 conversion, word-boundary estimation."""
from __future__ import annotations

import io
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"}


def to_mono(x: np.ndarray, channel: int | None = None) -> np.ndarray:
    if x.ndim == 1:
        return x
    if channel is not None:
        return x[:, channel]
    return x.mean(axis=1)


def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    if sr_in == sr_out:
        return x
    frac = Fraction(sr_out, sr_in).limit_denominator(1000)
    return resample_poly(x, frac.numerator, frac.denominator).astype(np.float32)


def _decode(src, channel: int | None) -> tuple[np.ndarray, int]:
    try:
        x, sr = sf.read(src, dtype="float32", always_2d=False)
    except Exception:
        # fallback for formats libsndfile can't read (e.g. some m4a/opus)
        import librosa  # optional dependency
        if isinstance(src, io.BytesIO):
            src.seek(0)
        x, sr = librosa.load(src, sr=None, mono=False)
        x = x.T if x.ndim == 2 else x
    return to_mono(np.asarray(x, dtype=np.float32), channel), int(sr)


def load_audio(path: str | Path, sr: int = SR, channel: int | None = None) -> np.ndarray:
    """Load any audio file as mono float32 at `sr`. `channel` picks one channel
    of a multichannel file (e.g. ch0 = processed beam of the device mic array)."""
    x, sr_in = _decode(str(path), channel)
    return resample(x, sr_in, sr)


def load_audio_bytes(data: bytes, sr: int = SR, channel: int | None = None) -> np.ndarray:
    x, sr_in = _decode(io.BytesIO(data), channel)
    return resample(x, sr_in, sr)


def f32_to_i16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


def i16_to_f32(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 32768.0


def save_wav(path: str | Path, x: np.ndarray, sr: int = SR) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr, subtype="PCM_16")


def active_bounds(x: np.ndarray, sr: int = SR, rel_db: float = -35.0,
                  frame_ms: float = 20.0, pad_ms: float = 30.0) -> tuple[int, int]:
    """Estimate [start, end) of the loudest contiguous-ish activity (energy based).
    Used to tighten wake-word timestamps and to locate words in unlabelled clips."""
    n = len(x)
    if n == 0:
        return 0, 0
    hop = max(1, int(sr * frame_ms / 1000))
    nfr = max(1, n // hop)
    frames = x[: nfr * hop].reshape(nfr, hop)
    db = 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-10)
    floor = np.percentile(db, 10)
    thr = max(db.max() + rel_db, floor + 6.0)
    act = np.where(db >= thr)[0]
    if len(act) == 0:
        return 0, n
    pad = int(sr * pad_ms / 1000)
    s = max(0, act[0] * hop - pad)
    e = min(n, (act[-1] + 1) * hop + pad)
    return int(s), int(e)


def list_audio(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTS)

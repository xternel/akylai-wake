"""Выгружает клипы из parquet-файлов data/raw/shared/ для прослушивания.

Запуск:
    python scripts/dump_shared.py                      # по 5 случайных клипов из каждого файла (всё в папке стирается)
    python scripts/dump_shared.py cloned.parquet       # из одного файла: по 5 клипов КАЖДОЙ метки (чужие выгрузки целы)
Результат: data/listen_shared/
Имя файла:
    <файл>_<номер>_[L<метка>_]<длина>ms_<RMS>dB[_w<начало>-<конец>]_<голос>_<текст>.wav
    w<начало>-<конец> — где в клипе слово (text_start_ms/text_end_ms или wake_word_start_ms/wake_word_end_ms).
"""
import io
import random
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SHARED_DIR = ROOT / "data" / "raw" / "shared"
OUT_DIR = ROOT / "data" / "listen_shared"

SEED = 0
N = 5


def safe(s, n=30):
    """Строка для имени файла: буквы, цифры, '-' и '_', остальное в '_'."""
    return re.sub(r"[^\w\-]+", "_", s).strip("_")[:n]


def voice_tag(voice_id):
    # 'catalog-smp_9c5c0c7a...' -> 'smp9c5c', системные голоса ('sys-aigul-ky') оставляем как есть
    return "smp" + voice_id.split("_")[-1][:4] if voice_id.startswith("catalog-smp_") else safe(voice_id, 20)


def word_span(meta):
    for a, b in (("text_start_ms", "text_end_ms"), ("wake_word_start_ms", "wake_word_end_ms")):
        if meta.get(a) is not None and not np.isnan(meta[a]):
            return f"w{meta[a]:.0f}-{meta[b]:.0f}"
    return None


def clip_name(src, i, wav, meta):
    x, sr = sf.read(io.BytesIO(wav), dtype="float32")
    rms_db = 20 * np.log10(max(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 1e-10))
    parts = [src, f"{i:02d}"]
    if "label" in meta and "set" in meta:  # выгрузка по меткам: пометим, чтобы файлы легко различались
        parts.append(f"L{meta['label']}")
    parts += [f"{1000 * len(x) / sr:.0f}ms", f"{rms_db:.1f}dB"]
    span = word_span(meta)
    if span:
        parts.append(span)
    voice = meta.get("voice_id") or meta.get("speaker_id")
    if voice:
        parts.append(voice_tag(voice))
    text = meta.get("text") or meta.get("word") or Path(meta.get("source_video") or "").stem
    if text:
        parts.append(safe(text))
    return "_".join(parts) + ".wav"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    one = sys.argv[1] if len(sys.argv) > 1 else None
    paths = [SHARED_DIR / one] if one else sorted(SHARED_DIR.glob("*.parquet"))
    for p in paths:  # стираем только то, что выгружали из тех же файлов
        for old in OUT_DIR.glob(f"{p.stem}_*.wav" if one else "*.wav"):
            old.unlink()

    rng = random.Random(SEED)
    for path in paths:
        table = pq.read_table(path)
        meta_rows = table.drop(["audio"]).to_pylist()
        audio = table["audio"]
        print(f"\n{path.stem} ({table.num_rows} клипов)")
        if one and "label" in meta_rows[0]:
            groups = [[k for k, m in enumerate(meta_rows) if m["label"] == lab] for lab in (1, 0)]
            picks = [r for g in groups for r in sorted(rng.sample(g, min(N, len(g))))]
        else:
            picks = sorted(rng.sample(range(table.num_rows), N))
        for i, row in enumerate(picks):
            wav = audio[row].as_py()["bytes"]
            name = clip_name(path.stem, i, wav, meta_rows[row])
            (OUT_DIR / name).write_bytes(wav)
            print(f"  строка {row:5d}: {name}")

    print(f"\nСохранено в {OUT_DIR}")


if __name__ == "__main__":
    main()

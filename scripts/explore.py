"""Статистика по каждому клипу датасета v2 -> CSV, сводка в консоль, гистограммы.

Запуск:
    python scripts/explore.py
Результат:
    data/meta/v2_stats.csv
    reports/explore/*.png
"""
import csv
import hashlib
import io
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # рисуем в файлы, окно не нужно
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "data" / "raw" / "hf" / "akylai_v2" / "data"
CSV_PATH = ROOT / "data" / "meta" / "v2_stats.csv"
PLOT_DIR = ROOT / "reports" / "explore"

CLIP_LEVEL = 0.999  # |сэмпл| >= этого значения (от полной шкалы) считаем клиппингом
SILENT_DB = -60.0  # тише этого клип считаем почти тишиной
DUR_TOL_MS = 10  # допуск между duration_ms из таблицы и реальной длиной аудио

FIELDS = [
    "file", "row", "label", "sr", "channels", "frames", "dur_ms_audio", "dur_ms_meta",
    "rms_db", "peak", "clip_frac", "wake_start_ms", "wake_end_ms", "wake_dur_ms",
    "ts_problem", "vad_segments_count", "vad_failed_status", "bytes", "md5",
]


def check_timestamps(label, start, end, dur, dur_meta, dur_audio):
    """Возвращает 'ok' или короткое название проблемы."""
    if start is None or end is None:
        return "ok" if label == 0 else "pos_without_ts"
    if label == 0:
        return "neg_with_ts"
    if not (0 <= start < end):
        return "bad_order"
    if dur is not None and dur != end - start:
        return "len_mismatch"
    if end > dur_meta:
        return "outside_meta"
    if end > dur_audio + DUR_TOL_MS:
        return "outside_audio"
    return "ok"


def clip_stats(wav_bytes):
    """Декодирует WAV и возвращает (sr, channels, frames, rms_db, peak, clip_frac)."""
    x, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    frames, channels = x.shape
    if x.size == 0:
        return sr, channels, 0, float("-inf"), 0.0, 0.0
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    rms_db = 20 * np.log10(max(rms, 1e-10))
    abs_x = np.abs(x)
    return sr, channels, frames, rms_db, float(abs_x.max()), float(np.mean(abs_x >= CLIP_LEVEL))


def collect_rows():
    files = sorted(DS_DIR.glob("*.parquet"))
    total = sum(pq.ParquetFile(p).metadata.num_rows for p in files)
    rows = []
    with tqdm(total=total, unit="clip") as bar:
        for p in files:
            row_idx = 0
            for batch in pq.ParquetFile(p).iter_batches(batch_size=256):
                for r in batch.to_pylist():
                    wav = r["audio"]["bytes"]
                    sr, ch, frames, rms_db, peak, clip = clip_stats(wav)
                    dur_audio = 1000 * frames / sr
                    rows.append({
                        "file": p.name, "row": row_idx, "label": r["label"],
                        "sr": sr, "channels": ch, "frames": frames,
                        "dur_ms_audio": round(dur_audio, 1), "dur_ms_meta": r["duration_ms"],
                        "rms_db": round(rms_db, 2), "peak": round(peak, 5), "clip_frac": round(clip, 6),
                        "wake_start_ms": r["wake_word_start_ms"], "wake_end_ms": r["wake_word_end_ms"],
                        "wake_dur_ms": r["wake_word_duration_ms"],
                        "ts_problem": check_timestamps(
                            r["label"], r["wake_word_start_ms"], r["wake_word_end_ms"],
                            r["wake_word_duration_ms"], r["duration_ms"], dur_audio),
                        "vad_segments_count": r["vad_segments_count"],
                        "vad_failed_status": r["vad_failed_status"],
                        "bytes": len(wav), "md5": hashlib.md5(wav).hexdigest(),
                    })
                    row_idx += 1
                bar.update(batch.num_rows)
    return rows


def pct(a, qs=(0, 1, 5, 50, 95, 99, 100)):
    return "  ".join(f"p{q}={np.percentile(a, q):.1f}" for q in qs)


def print_summary(rows):
    n = len(rows)
    label = np.array([r["label"] for r in rows])
    dur = np.array([r["dur_ms_audio"] for r in rows])
    rms = np.array([r["rms_db"] for r in rows])
    peak = np.array([r["peak"] for r in rows])
    clip = np.array([r["clip_frac"] for r in rows])

    print(f"\n===== СВОДКА: {n} клипов =====")
    print("sample rate:", dict(Counter(r["sr"] for r in rows)))
    print("каналы:     ", dict(Counter(r["channels"] for r in rows)))
    print(f"суммарно часов: {dur.sum() / 3.6e6:.2f}")

    for lab in (0, 1):
        m = label == lab
        print(f"\n--- label={lab} ({m.sum()} клипов) ---")
        print("длительность, мс:", pct(dur[m]))
        print("RMS, dBFS:       ", pct(rms[m]))
        print("пик (0..1):      ", pct(peak[m], (1, 50, 99, 100)))

    print("\n--- проблемы ---")
    mism = sum(abs(r["dur_ms_audio"] - r["dur_ms_meta"]) > DUR_TOL_MS for r in rows)
    print(f"длина аудио != duration_ms из таблицы (>{DUR_TOL_MS} мс): {mism}")
    print(f"почти тишина (RMS < {SILENT_DB:.0f} dB): {(rms < SILENT_DB).sum()}")
    print(f"клипов с клиппингом (clip_frac > 0): {(clip > 0).sum()}, из них >1% сэмплов: {(clip > 0.01).sum()}")
    print(f"пик == 1.0 (упёрся в потолок): {(peak >= CLIP_LEVEL).sum()}")
    print("таймстемпы слова:", dict(Counter(r["ts_problem"] for r in rows)))

    by_md5 = {}
    for r in rows:
        by_md5.setdefault(r["md5"], []).append(r)
    dup_groups = [g for g in by_md5.values() if len(g) > 1]
    extra = sum(len(g) - 1 for g in dup_groups)
    conflict = sum(len({r["label"] for r in g}) > 1 for g in dup_groups)
    print(f"дубликаты (одинаковый md5): групп {len(dup_groups)}, лишних клипов {extra}, "
          f"групп с РАЗНЫМИ label: {conflict}")


def hist(name, series, xlabel, bins=60, logy=False):
    """series: {подпись: массив значений}. Рисует наложенные гистограммы по классам."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for title, values in series.items():
        values = np.asarray([v for v in values if v is not None and np.isfinite(v)])
        if len(values):
            ax.hist(values, bins=bins, alpha=0.55, label=f"{title} (n={len(values)})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("число клипов")
    if logy:
        ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{name}.png", dpi=120)
    plt.close(fig)


def make_plots(rows):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    def by_label(key):
        return {"label=0 (нет слова)": [r[key] for r in rows if r["label"] == 0],
                "label=1 (Акылай)": [r[key] for r in rows if r["label"] == 1]}

    hist("duration_ms", by_label("dur_ms_audio"), "длительность, мс")
    hist("rms_db", by_label("rms_db"), "RMS, dBFS")
    hist("peak", by_label("peak"), "пик (доля от полной шкалы)")
    hist("clip_frac", by_label("clip_frac"), "доля клиппинга в клипе", logy=True)
    pos = [r for r in rows if r["label"] == 1]
    hist("wake_start_ms", {"label=1": [r["wake_start_ms"] for r in pos]}, "начало слова, мс")
    hist("wake_dur_ms", {"label=1": [r["wake_dur_ms"] for r in pos]}, "длительность слова, мс")
    print(f"\nГрафики: {PLOT_DIR}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = collect_rows()

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV: {CSV_PATH}")

    print_summary(rows)
    make_plots(rows)


if __name__ == "__main__":
    main()

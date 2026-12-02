"""Выгружает набор клипов в data/listen/ для прослушивания.

Группы: 30 случайных позитивов, 30 случайных негативов,
10 самых коротких, 10 самых длинных, 10 самых тихих.

Запуск:
    python scripts/dump_listen.py
Имя файла:
    <группа>_<номер>_L<label>_<длина>ms_<RMS>dB_sr<частота>[_w<начало>-<конец>]_<шард>r<строка>.wav
    w<начало>-<конец> — таймстемпы слова в мс, только у позитивов.
"""
import csv
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "meta" / "v2_stats.csv"
DS_DIR = ROOT / "data" / "raw" / "hf" / "akylai_v2" / "data"
OUT_DIR = ROOT / "data" / "listen"

SEED = 0
N_RANDOM = 30
N_EXTREME = 10


def load_rows():
    with open(CSV_PATH, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
        r["row"] = int(r["row"])
        r["dur"] = float(r["dur_ms_audio"])
        r["rms"] = float(r["rms_db"])
    return rows


def pick_groups(rows):
    rng = random.Random(SEED)
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    return {
        "pos": rng.sample(pos, N_RANDOM),
        "neg": rng.sample(neg, N_RANDOM),
        "short": sorted(rows, key=lambda r: r["dur"])[:N_EXTREME],
        "long": sorted(rows, key=lambda r: -r["dur"])[:N_EXTREME],
        "quiet": sorted(rows, key=lambda r: r["rms"])[:N_EXTREME],
    }


def clip_name(group, i, r):
    name = f"{group}_{i:02d}_L{r['label']}_{r['dur']:.0f}ms_{r['rms']:.1f}dB_sr{r['sr']}"
    if r["label"] == 1:
        name += f"_w{r['wake_start_ms']}-{r['wake_end_ms']}"
    return f"{name}_{r['file'][6:11]}r{r['row']}.wav"


class AudioReader:
    """Достаёт байты WAV по (файл, номер строки), читая только нужную row group."""

    def __init__(self):
        self._pf = {}
        self._cache = {}  # (файл, row group) -> список байтов

    def get(self, file, row):
        if file not in self._pf:
            self._pf[file] = pq.ParquetFile(DS_DIR / file)
        pf = self._pf[file]
        start = 0
        for rg in range(pf.num_row_groups):
            n = pf.metadata.row_group(rg).num_rows
            if row < start + n:
                key = (file, rg)
                if key not in self._cache:
                    self._cache.clear()  # держим в памяти одну row group
                    col = pf.read_row_group(rg, columns=["audio"])["audio"]
                    self._cache[key] = [x["bytes"] for x in col.to_pylist()]
                return self._cache[key][row - start]
            start += n
        raise IndexError(f"{file}: строка {row} вне файла")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    groups = pick_groups(load_rows())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.wav"):  # чтобы остатки прошлого запуска не путались с новыми
        old.unlink()

    # Сортируем по (файл, строка), чтобы каждую row group читать один раз
    jobs = [(g, i, r) for g, rs in groups.items() for i, r in enumerate(rs)]
    jobs.sort(key=lambda j: (j[2]["file"], j[2]["row"]))

    reader = AudioReader()
    for g, i, r in jobs:
        (OUT_DIR / clip_name(g, i, r)).write_bytes(reader.get(r["file"], r["row"]))

    print(f"Сохранено {len(jobs)} файлов в {OUT_DIR}")
    for g, rs in groups.items():
        print(f"  {g:6s} {len(rs)} клипов")


if __name__ == "__main__":
    main()

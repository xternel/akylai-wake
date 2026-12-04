"""Выгружает позитивы для сравнения «хвоста» (16 кГц) и основного массива (22 050 Гц).

20 случайных позитивов с sr=16000 -> tail_*, 20 с sr=22050 -> main_*.
Имена в том же формате, что у dump_listen.py.

Запуск:
    python scripts/dump_compare.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # нужно при запуске с -I
from dump_listen import AudioReader, ROOT, clip_name, load_rows

OUT_DIR = ROOT / "data" / "listen_compare"
SEED = 0
N = 20


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = load_rows()
    rng = random.Random(SEED)
    groups = {
        sr_group: rng.sample([r for r in rows if r["label"] == 1 and r["sr"] == sr], N)
        for sr_group, sr in (("tail", "16000"), ("main", "22050"))
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.wav"):
        old.unlink()

    # Сортируем по (файл, строка), чтобы каждую row group читать один раз
    jobs = [(g, i, r) for g, rs in groups.items() for i, r in enumerate(rs)]
    jobs.sort(key=lambda j: (j[2]["file"], j[2]["row"]))

    reader = AudioReader()
    for g, i, r in jobs:
        (OUT_DIR / clip_name(g, i, r)).write_bytes(reader.get(r["file"], r["row"]))

    print(f"Сохранено {len(jobs)} файлов в {OUT_DIR}")


if __name__ == "__main__":
    main()

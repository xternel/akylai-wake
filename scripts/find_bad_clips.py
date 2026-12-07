"""Список плохих клипов датасета v2: data/meta/v2_stats.csv -> configs/exclusions/v2_bad.csv.

Критерии (клип плохой, если выполнен хотя бы один):
    vad_fail  - VAD не нашёл речь (vad_failed_status == 'true')
    short     - короче MIN_DUR_MS
    quiet     - тише MIN_RMS_DB (почти тишина)
    dup       - точная копия (md5) клипа, который уже встречался раньше; первый экземпляр остаётся

Запуск:
    python scripts/find_bad_clips.py
Результат читает scripts/prepare_data.py (ключ exclude_csv в configs/default.yaml).
"""
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATS_CSV = ROOT / "data" / "meta" / "v2_stats.csv"
BAD_CSV = ROOT / "configs" / "exclusions" / "v2_bad.csv"

# label=0, но в аудио слышно «Акылай» (проверено на слух); (файл, строка)
MISLABELED_AKYLAI = {
    # по срабатываниям A_v2 на test
    ("train-00007-of-00008.parquet", 1543),
    ("train-00007-of-00008.parquet", 3028),
    ("train-00007-of-00008.parquet", 3837),
    # по самым высоким оценкам A_v2 на всех негативах (первые 7 из 10 прослушаны, три из них «Акылай»)
    ("train-00007-of-00008.parquet", 1316),
    ("train-00007-of-00008.parquet", 1690),
    ("train-00007-of-00008.parquet", 1922),
    # «Агылай» (озвончённое «к»): вариант произношения имени, модель принимает его за «Акылай» с оценкой 1.0
    ("train-00006-of-00008.parquet", 2665),
}

MIN_DUR_MS = 300  # как в explore.py: короче этого — обрывок, а не слово
MIN_RMS_DB = -60.0  # как SILENT_DB в explore.py


def reasons_for(r, seen_md5):
    why = []
    if r["vad_failed_status"] == "true":
        why.append("vad_fail")
    if float(r["dur_ms_audio"]) < MIN_DUR_MS:
        why.append("short")
    if float(r["rms_db"]) < MIN_RMS_DB:
        why.append("quiet")
    if r["md5"] in seen_md5:
        why.append("dup")
    seen_md5.add(r["md5"])
    return why


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(STATS_CSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    seen_md5 = set()
    bad = []
    for r in rows:  # порядок файл/строка из explore.py, поэтому «первый экземпляр» стабилен
        why = reasons_for(r, seen_md5)
        if (r["file"], int(r["row"])) in MISLABELED_AKYLAI:
            why.append("mislabeled_akylai")
        if why:
            bad.append({"file": r["file"], "row": r["row"], "label": r["label"],
                        "sr": r["sr"], "reasons": "+".join(why)})

    BAD_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(BAD_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "row", "label", "sr", "reasons"])
        w.writeheader()
        w.writerows(bad)

    print(f"Плохих клипов: {len(bad)} из {len(rows)} ({len(bad) / len(rows):.2%}) -> {BAD_CSV}")
    reasons = Counter(x for b in bad for x in b["reasons"].split("+"))
    print("по причинам (пересекаются):", dict(reasons))
    print("по label:", dict(Counter(b["label"] for b in bad)))
    print("по частоте:", dict(Counter(b["sr"] for b in bad)))


if __name__ == "__main__":
    main()

"""Что из Simonlob/Wake_word_Akylai (data/raw/hf/simonlob_2024) исключить, чтобы осталось только новое.

Хвост 16 кГц у akylai_v2 целиком входит в этот датасет, поэтому клип исключается, если:
    dup_v2   - его md5 есть среди клипов akylai_v2 с исходной частотой 16 кГц (по data/meta/v2_stats.csv)
    dup_self - точная копия клипа, который в Simonlob уже встречался раньше (первый остаётся)
    short    - короче MIN_DUR_MS
    quiet    - тише MIN_RMS_DB

Запуск:
    python scripts/make_simonlob_exclude.py
Результат: configs/exclusions/simonlob_exclude.csv (читает prepare_data.py, ключ exclude_csv).
"""
import csv
import hashlib
import io
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SIMONLOB_DIR = ROOT / "data" / "raw" / "hf" / "simonlob_2024"
STATS_CSV = ROOT / "data" / "meta" / "v2_stats.csv"
OUT_CSV = ROOT / "configs" / "exclusions" / "simonlob_exclude.csv"

MIN_DUR_MS = 300  # как в find_bad_clips.py
MIN_RMS_DB = -60.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(STATS_CSV, encoding="utf-8", newline="") as f:
        v2_tail_md5 = {r["md5"] for r in csv.DictReader(f) if r["sr"] == "16000"}

    seen, excluded, kept = set(), [], Counter()
    for path in sorted(SIMONLOB_DIR.rglob("*.parquet")):
        row0 = 0  # номер строки в файле, как считает prepare_data.py
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            for j, (a, label) in enumerate(zip(batch["audio"].to_pylist(), batch["label"].to_pylist())):
                md5 = hashlib.md5(a["bytes"]).hexdigest()
                x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
                rms_db = 20 * np.log10(max(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 1e-10))
                why = []
                if md5 in v2_tail_md5:
                    why.append("dup_v2")
                if md5 in seen:
                    why.append("dup_self")
                if 1000 * len(x) / sr < MIN_DUR_MS:
                    why.append("short")
                if rms_db < MIN_RMS_DB:
                    why.append("quiet")
                seen.add(md5)
                if why:
                    excluded.append({"file": path.name, "row": row0 + j, "label": label, "reasons": "+".join(why)})
                else:
                    kept[(path.name, label)] += 1
            row0 += batch.num_rows

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "row", "label", "reasons"])
        w.writeheader()
        w.writerows(excluded)

    print(f"исключено: {len(excluded)} -> {OUT_CSV}")
    print("по причинам (пересекаются):", dict(Counter(x for e in excluded for x in e["reasons"].split("+"))))
    print("исключено по label:", dict(Counter(e["label"] for e in excluded)))
    print("останется (файл, label):", dict(kept), "| всего:", sum(kept.values()))


if __name__ == "__main__":
    main()

"""Сбойные клипы из data/raw/shared/cloned.parquet (клонированные голоса): список для exclude_csv.

Клип исключается, если:
    silent_word - позитив, у которого окно слова (wake_word_start_ms..end_ms) тише MIN_RMS_DB: метка «Акылай» на тишине
    silent      - весь клип тише MIN_RMS_DB (клон выдал тишину)
    short       - короче MIN_DUR_MS (текст не уместился: «Кылайын, бери кел.» за 320 мс — оборванный синтез)
    dup         - точная копия клипа, который уже встречался раньше

Запуск:
    python scripts/make_cloned_exclude.py
Результат: configs/exclusions/cloned_exclude.csv (читает prepare_data.py, ключ exclude_csv).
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
SRC = ROOT / "data" / "raw" / "shared" / "cloned.parquet"
OUT_CSV = ROOT / "configs" / "exclusions" / "cloned_exclude.csv"

MIN_RMS_DB = -50.0
MIN_DUR_MS = 150  # слово или фраза короче 150 мс не бывает


def rms_db(x):
    return 20 * np.log10(max(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 1e-10)) if len(x) else -200.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    table = pq.read_table(SRC)
    meta = table.drop(["audio"]).to_pylist()
    audio = table["audio"]
    seen, excluded, kept = set(), [], Counter()
    for i, m in enumerate(meta):
        wav = audio[i].as_py()["bytes"]
        x, sr = sf.read(io.BytesIO(wav), dtype="float32")
        md5 = hashlib.md5(wav).hexdigest()
        why = []
        if m["label"] == 1:
            s, e = int(m["wake_word_start_ms"] * sr / 1000), int(m["wake_word_end_ms"] * sr / 1000)
            if rms_db(x[s:e]) < MIN_RMS_DB:
                why.append("silent_word")
        if rms_db(x) < MIN_RMS_DB:
            why.append("silent")
        if 1000 * len(x) / sr < MIN_DUR_MS:
            why.append("short")
        if md5 in seen:
            why.append("dup")
        seen.add(md5)
        if why:
            excluded.append({"file": SRC.name, "row": i, "label": m["label"], "speaker": m["speaker_id"], "reasons": "+".join(why)})
        else:
            kept[m["label"]] += 1

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "row", "label", "speaker", "reasons"])
        w.writeheader()
        w.writerows(excluded)
    print(f"исключено: {len(excluded)} из {len(meta)} -> {OUT_CSV}")
    print("по причинам (пересекаются):", dict(Counter(x for e in excluded for x in e["reasons"].split("+"))))
    print("исключено по label:", dict(Counter(e["label"] for e in excluded)))
    print("останется: позитивов", kept[1], "| негативов", kept[0])


if __name__ == "__main__":
    main()

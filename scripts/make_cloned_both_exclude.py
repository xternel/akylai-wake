"""Брак среди позитивов cloned.parquet: «Акылай» не находят ОБА детектора — STT akylai.com и модель.

Вход: data/meta/cloned_stt.csv (это пишет `python scripts/akylai_stt_check.py clones`) и data/raw/shared/cloned.parquet.
Клип в списке, если STT не нашёл «Акылай» (и сегмент не склеен с соседним клипом) И модель оценивает его < 0.5.
Если не согласен хотя бы один детектор, клип остаётся: STT ошибается на акцентах клонов, а модель — на незнакомых голосах.

Список в репозитории (66 клипов) построен моделью A_v2 (runs/A_v2/best.pt).

    python scripts/make_cloned_both_exclude.py [--model runs/A_v2/best.pt] [--out configs/exclusions/cloned_both_exclude.csv]
"""
import argparse
import collections as C
import csv
import io
import sys
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from akylai_wake.model import load_checkpoint  # noqa: E402
from akylai_wake.streaming import TorchScorer, build_sessions  # noqa: E402

SRC = ROOT / "data" / "raw" / "shared" / "cloned.parquet"
STT_CSV = ROOT / "data" / "meta" / "cloned_stt.csv"
MODEL_LOW = 0.5


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / "A_v2" / "best.pt"))
    ap.add_argument("--out", default=str(ROOT / "configs" / "exclusions" / "cloned_both_exclude.csv"))
    a = ap.parse_args()

    stt = {int(r["row"]): r for r in csv.DictReader(open(STT_CSV, encoding="utf-8"))}
    rows = sorted(stt)
    table = pq.read_table(SRC)
    meta = table.drop(["audio"]).to_pylist()
    audio = table["audio"]
    items = []
    for i in rows:
        x, sr = sf.read(io.BytesIO(audio[i].as_py()["bytes"]), dtype="float32")
        items.append((x, int(meta[i]["wake_word_start_ms"] * sr / 1000), int(meta[i]["wake_word_end_ms"] * sr / 1000)))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(a.model, dev)
    cfg = ck["config"]
    hop = int(cfg["hop_sec"] * 16000)
    scorer = TorchScorer(model, int(cfg["window_sec"] * 16000), hop, dev)
    stream, targets = build_sessions(items, None, "clean", hop, 16000, 4.0, seed=11)
    s = scorer.score(stream)
    score = {i: float(s[lo:hi + 1].max()) if hi >= lo and lo < len(s) else 0.0 for i, (lo, hi) in zip(rows, targets)}

    bad = [i for i in rows if stt[i]["merged"] != "True" and stt[i]["has_akylai"] != "True" and score[i] < MODEL_LOW]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "row", "label", "speaker", "stt_text", "model_score", "reasons"])
        for i in bad:
            w.writerow([SRC.name, i, 1, stt[i]["speaker"], stt[i]["stt_text"], f"{score[i]:.4f}", "stt_no_akylai+model_low"])
    print(f"позитивов проверено {len(rows)}; брак (оба детектора «нет»): {len(bad)} -> {a.out}")
    print("по голосам (топ-6):", C.Counter(stt[i]["speaker"] for i in bad).most_common(6))


if __name__ == "__main__":
    main()

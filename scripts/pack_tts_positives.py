"""Годные позитивы akylai.com -> data/share/akylai_tts_positives.parquet (формат tts_hard_negatives.parquet).

Колонки как у tts_hard_negatives: audio (struct bytes+path, WAV 16 кГц моно PCM16), label (=1), word (фраза),
voice_id (id голоса в API akylai.com), duration_ms. Берутся все клипы из data/meta/synth_stt.csv,
кроме перечисленных в configs/exclusions/synth_both_exclude.csv (брак: STT и модель оба говорят «нет»).

    python scripts/pack_tts_positives.py
"""
import csv
import io
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from akylai_wake.audio import load_audio  # noqa: E402

REF = ROOT / "data" / "raw" / "shared" / "tts_hard_negatives.parquet"
SRC = ROOT / "data" / "raw" / "synth" / "positive"
OUT = ROOT / "data" / "share" / "akylai_tts_positives.parquet"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    meta = ROOT / "data" / "meta"
    rows = list(csv.DictReader(open(meta / "synth_stt.csv", encoding="utf-8")))
    bad = {r["path"] for r in csv.DictReader(open(ROOT / "configs" / "exclusions" / "synth_both_exclude.csv", encoding="utf-8"))}
    good = [r for r in rows if r["path"] not in bad]

    audio, label, word, voice, dur = [], [], [], [], []
    for r in good:
        x = load_audio(SRC / r["path"])  # 16 кГц моно
        buf = io.BytesIO()
        sf.write(buf, x, 16000, format="WAV", subtype="PCM_16")
        audio.append({"bytes": buf.getvalue(), "path": r["path"].replace("/", "_")})
        label.append(1)
        word.append(r["text"])
        voice.append(r["voice_id"])
        dur.append(round(1000 * len(x) / 16000))

    ref = pq.read_schema(REF)  # типы берём у образца, чтобы формат совпал
    table = pa.table({"audio": pa.array(audio, type=ref.field("audio").type), "label": pa.array(label, type=ref.field("label").type),
                      "word": pa.array(word, type=ref.field("word").type), "voice_id": pa.array(voice, type=ref.field("voice_id").type),
                      "duration_ms": pa.array(dur, type=ref.field("duration_ms").type)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, OUT)
    back = pq.read_schema(OUT)
    print(f"годных {len(good)} из {len(rows)} (брак {len(bad)}), голосов {len(set(voice))} -> {OUT} ({OUT.stat().st_size / 1e6:.1f} МБ)")
    print("колонки как у образца:", [f.name for f in back] == [f.name for f in ref], "| типы совпадают:", all(back.field(f.name).type == f.type for f in ref))


if __name__ == "__main__":
    main()

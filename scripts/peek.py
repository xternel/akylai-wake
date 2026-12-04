"""Быстрый взгляд на датасет: файлы, колонки, число строк, частота, длительность, примеры (без аудио).

Запуск:
    python scripts/peek.py                         # data/raw/hf/akylai_v2
    python scripts/peek.py path/to/dataset_dir     # все parquet в папке как один датасет
    python scripts/peek.py path/to/file.parquet    # один файл
"""
import io
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "data" / "raw" / "hf" / "akylai_v2"
AUDIO_COL = "audio"
TOP_N = 8  # сколько самых частых значений показывать у текстовых колонок
MAX_LEN = 60  # длинные строки в примерах обрезаем


def short(value):
    s = repr(value)
    return s if len(s) <= MAX_LEN else s[:MAX_LEN] + "…"


def audio_stats(parquets):
    """Частота, каналы и длительность по заголовкам WAV; само аудио не декодируем."""
    srs, chans, durs, bad = Counter(), Counter(), [], 0
    for p in parquets:
        for a in pq.read_table(p, columns=[AUDIO_COL])[AUDIO_COL].to_pylist():
            try:
                info = sf.info(io.BytesIO(a["bytes"]))
            except Exception:
                bad += 1
                continue
            srs[info.samplerate] += 1
            chans[info.channels] += 1
            durs.append(1000 * info.frames / info.samplerate)
    return srs, chans, np.array(durs), bad


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # иначе на Windows русский текст превращается в кракозябры
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR

    # 1. Какие файлы лежат
    print(f"== Файлы в {target} ==")
    if target.is_file():
        files = [target]
    else:
        files = sorted(p for p in target.rglob("*") if p.is_file() and ".cache" not in p.parts)
    for p in files:
        print(f"  {p.name}  {p.stat().st_size / 1e6:8.1f} МБ")

    parquets = [p for p in files if p.suffix == ".parquet"]

    # 2. Колонки и число строк — из метаданных parquet, данные не читаем
    print("\n== Колонки (схема) ==")
    schema = pq.ParquetFile(parquets[0]).schema_arrow
    for field in schema:
        print(f"  {field.name}: {field.type}")

    total = sum(pq.ParquetFile(p).metadata.num_rows for p in parquets)
    print(f"\n== Строк всего: {total} (в {len(parquets)} файлах) ==")

    # 3. Частота, каналы, длительность — по заголовкам аудио
    if AUDIO_COL in schema.names:
        srs, chans, durs, bad = audio_stats(parquets)
        print("\n== Аудио ==")
        print(f"  частота: {dict(srs)}  каналы: {dict(chans)}  не читается: {bad}")
        if len(durs):
            qs = "  ".join(f"p{q}={np.percentile(durs, q):.0f}" for q in (0, 5, 50, 95, 100))
            print(f"  длительность, мс: {qs}  всего {durs.sum() / 3.6e6:.2f} ч")

    # 4. Читаем все колонки КРОМЕ аудио — это быстро и занимает мало памяти
    cols = [f.name for f in schema if f.name != AUDIO_COL]
    table = pa.concat_tables([pq.read_table(p, columns=cols) for p in parquets])

    print("\n== Значения колонок (label и текстовые) ==")
    for name in table.column_names:
        if name != "label" and not pa.types.is_string(table[name].type) \
                and not pa.types.is_large_string(table[name].type):
            continue
        counts = Counter(table[name].to_pylist())
        top = ", ".join(f"{short(v)}×{n}" for v, n in counts.most_common(TOP_N))
        print(f"  {name}: {len(counts)} разных; частые: {top}")

    # 5. Три примера: первая, средняя и последняя строки
    print("\n== 3 примера строк (без audio) ==")
    for i in (0, table.num_rows // 2, table.num_rows - 1):
        print(f"  --- строка {i} ---")
        for name, value in table.slice(i, 1).to_pylist()[0].items():
            print(f"    {name}: {short(value)}")


if __name__ == "__main__":
    main()

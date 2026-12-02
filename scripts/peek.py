"""Быстрый взгляд на датасет: файлы, колонки, число строк, примеры (без аудио).

Запуск:
    python scripts/peek.py                      # data/raw/hf/akylai_v2
    python scripts/peek.py path/to/dataset_dir
"""
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "data" / "raw" / "hf" / "akylai_v2"
AUDIO_COL = "audio"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # иначе на Windows русский текст превращается в кракозябры
    ds_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR

    # 1. Какие файлы лежат
    print(f"== Файлы в {ds_dir} ==")
    files = sorted(p for p in ds_dir.rglob("*") if p.is_file() and ".cache" not in p.parts)
    for p in files:
        print(f"  {p.relative_to(ds_dir)}  {p.stat().st_size / 1e6:8.1f} МБ")

    parquets = [p for p in files if p.suffix == ".parquet"]

    # 2. Колонки и число строк — из метаданных parquet, данные не читаем
    print("\n== Колонки (схема) ==")
    schema = pq.ParquetFile(parquets[0]).schema_arrow
    for field in schema:
        print(f"  {field.name}: {field.type}")

    total = sum(pq.ParquetFile(p).metadata.num_rows for p in parquets)
    print(f"\n== Строк всего: {total} (в {len(parquets)} файлах) ==")

    # 3. Читаем все колонки КРОМЕ аудио — это быстро и занимает мало памяти
    cols = [f.name for f in schema if f.name != AUDIO_COL]
    table = pa.concat_tables([pq.read_table(p, columns=cols) for p in parquets])

    print("\n== Распределение label ==")
    for label, n in sorted(Counter(table["label"].to_pylist()).items()):
        print(f"  label={label}: {n} ({n / table.num_rows:.1%})")

    # 4. Три примера: первая, средняя и последняя строки
    print("\n== 3 примера строк (без audio) ==")
    for i in (0, table.num_rows // 2, table.num_rows - 1):
        print(f"  --- строка {i} ---")
        for name, value in table.slice(i, 1).to_pylist()[0].items():
            print(f"    {name}: {value!r}")


if __name__ == "__main__":
    main()

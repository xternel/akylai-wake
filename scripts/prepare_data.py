"""Convert every data source in the config into memory-mapped pools.

    python scripts/prepare_data.py --config configs/default.yaml

Re-run it whenever you add data (it rebuilds all pools from scratch, ~minutes).
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import zlib
from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from akylai_wake.audio import (SR, active_bounds, f32_to_i16, list_audio,  # noqa: E402
                               load_audio, load_audio_bytes)
from akylai_wake.pools import ROLES, SPLITS, PoolWriter  # noqa: E402


def choose_split(key: str, fixed: str, val_frac: float, test_frac: float) -> str:
    h = (zlib.crc32(key.encode("utf-8")) % 10000) / 10000.0
    if fixed == "half":  # half of the clips to train, half to test, no val
        return "test" if h < 0.5 else "train"
    if fixed != "auto":
        return fixed
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"


class Writers:
    def __init__(self, root: Path):
        self.root = root
        self._w: dict[tuple[str, str], PoolWriter] = {}
        self.secs = defaultdict(float)

    def get(self, role: str, split: str) -> PoolWriter:
        k = (role, split)
        if k not in self._w:
            self._w[k] = PoolWriter(self.root, role, split)
        return self._w[k]

    def add(self, role, split, x_f32, ww=None, **meta):
        self.get(role, split).add(f32_to_i16(x_f32), ww, **meta)
        self.secs[(role, split)] += len(x_f32) / SR

    def close(self):
        for w in self._w.values():
            w.close()
        # make sure every role/split exists (empty) so loaders never crash
        for r in ROLES:
            for s in SPLITS:
                if (r, s) not in self._w and r != "mined":
                    PoolWriter(self.root, r, s).close()


def tighten(x: np.ndarray, s: int, e: int) -> tuple[int, int]:
    """Shrink [s, e) to where the energy actually is (timestamps often include silence)."""
    s, e = max(0, s), min(len(x), e)
    if e - s < int(0.15 * SR):
        return s, e
    a, b = active_bounds(x[s:e], rel_db=-30.0, pad_ms=20)
    if b - a < int(0.15 * SR):
        return s, e
    return s + a, s + b


def cv_excluded_files(src: dict) -> set[str]:
    words = [w.lower() for w in src.get("exclude_text_containing", [])]
    tsvs = src.get("cv_tsv") or []
    if isinstance(tsvs, str):  # one file or a list: clips outside validated.tsv have text elsewhere
        tsvs = [tsvs]
    bad = set()
    for tsv in tsvs:
        if not words or not Path(tsv).exists():
            continue
        with open(tsv, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if any(w in (row.get("sentence") or "").lower() for w in words):
                    bad.add(row["path"])
    return bad


def filter_by_name(files: list[Path], src: dict) -> list[Path]:
    """Apply `pattern` (keep) and `exclude` (drop) to file NAMES only, ignoring case.
    The folder name is deliberately not matched: 'real_rirs_isotropic_noises' contains
    'rir' *and* 'noise', so matching it would let every file through."""
    pat, exc = src.get("pattern"), src.get("exclude")
    if pat:
        files = [f for f in files if fnmatchcase(f.name.lower(), pat.lower())]
    if exc:  # one mask or a list of masks
        masks = [exc] if isinstance(exc, str) else exc
        files = [f for f in files if not any(fnmatchcase(f.name.lower(), m.lower()) for m in masks)]
    return files


def load_path_exclusions(src: dict) -> set[str]:
    """wav_dir: relative paths (column `path`, posix style) listed in `exclude_csv`."""
    paths = src.get("exclude_csv") or []
    if isinstance(paths, str):
        paths = [paths]
    out = set()
    for p in paths:
        if not Path(p).exists():
            sys.exit(f"[{src['name']}] exclude_csv not found: {p}")
        with open(p, encoding="utf-8", newline="") as f:
            out |= {r["path"] for r in csv.DictReader(f)}
    return out


def load_exclusions(src: dict) -> set[tuple[str, int]]:
    """(parquet file name, row inside that file) pairs listed in `exclude_csv` (one path or a list of paths)."""
    paths = src.get("exclude_csv") or []
    if isinstance(paths, str):
        paths = [paths]
    out = set()
    for path in paths:
        if not Path(path).exists():
            # a silently ignored list would put the junk clips back in, so fail loudly
            sys.exit(f"[{src['name']}] exclude_csv not found: {path} (see the make_*_exclude / find_bad_clips scripts)")
        with open(path, encoding="utf-8", newline="") as f:
            out |= {(r["file"], int(r["row"])) for r in csv.DictReader(f)}
    return out


def do_hf_parquet(src: dict, wr: Writers, cfg: dict) -> Counter:
    import pyarrow.parquet as pq

    root = Path(src["path"])
    files = [root] if root.is_file() else sorted(root.rglob("*.parquet"))  # one file or a folder
    if not files:
        print(f"  [skip] no parquet files under {root}")
        return Counter()
    pc = cfg["prepare"]
    acol = src.get("audio_column", "audio")
    lcol = src.get("label_column", "label")
    scol, ecol = src.get("start_ms_column"), src.get("end_ms_column")
    pos_label = src.get("positive_label", 1)
    fixed_role = src.get("role")  # optional: force every row into one role
    negative_role = src.get("negative_role", "negative")  # role of rows whose label is not positive_label
    excluded = load_exclusions(src)
    half_sr = src.get("half_if_orig_sr")
    test_speakers = set(src.get("test_speakers", []))  # speaker_id values held out WHOLE for test
    stats = Counter()
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        cols = [c for c in [acol, lcol, scol, ecol, "vad_failed_status", "speaker", "speaker_id", src.get("speaker_column")]
                if c and c in pf.schema_arrow.names]
        row0 = 0  # row of the batch's first clip inside this file (same numbering as explore.py)
        for bi, batch in enumerate(pf.iter_batches(columns=cols, batch_size=512)):
            d = batch.to_pydict()
            for j in range(batch.num_rows):
                if (fpath.name, row0 + j) in excluded:
                    stats["excluded_bad"] += 1
                    continue
                a = d[acol][j]
                raw = a["bytes"] if isinstance(a, dict) else a
                if raw is None:
                    stats["no_audio"] += 1
                    continue
                try:
                    x = load_audio_bytes(raw)
                except Exception:
                    stats["decode_error"] += 1
                    continue
                if len(x) < int(0.1 * SR):
                    stats["too_short"] += 1
                    continue
                if fixed_role:
                    role = fixed_role
                else:
                    role = "positive" if d[lcol][j] == pos_label else negative_role
                spk = (d.get(src.get("speaker_column")) or d.get("speaker") or d.get("speaker_id") or [None] * batch.num_rows)[j]
                key = f"{src['name']}|{spk}" if spk else f"{src['name']}|{fpath.name}|{bi}|{j}"
                split = choose_split(key, src.get("split", "auto"),
                                     pc["val_fraction"], pc["test_fraction"])
                if half_sr and sf.info(io.BytesIO(raw)).samplerate == half_sr:
                    split = choose_split(key, "half", pc["val_fraction"], pc["test_fraction"])
                    stats["half_split_sr"] += 1
                if spk in test_speakers:
                    split = "test"
                    stats["forced_test_speaker"] += 1
                ww = None
                if role == "positive":
                    vad_failed = str((d.get("vad_failed_status") or ["false"] * batch.num_rows)[j]).lower() == "true"
                    if scol in d and ecol in d and not vad_failed:
                        s = int(d[scol][j] * SR / 1000)
                        e = int(d[ecol][j] * SR / 1000)
                        if e <= s:
                            s, e = active_bounds(x)
                    else:
                        s, e = active_bounds(x)
                    if pc.get("tighten_word_bounds", True):
                        s, e = tighten(x, s, e)
                    ww = (s, e)
                wr.add(role, split, x, ww, source=src["name"], speaker=spk or "", name=f"{fpath.name}:{bi}:{j}")
                stats[f"{role}/{split}"] += 1
            row0 += batch.num_rows
        print(f"    {fpath.name}: {dict(stats)}")
    return stats


def do_wav_dir(src: dict, wr: Writers, cfg: dict) -> Counter:
    root = Path(src["path"])
    files = filter_by_name(list_audio(root), src)
    bad_paths = load_path_exclusions(src)
    if bad_paths:
        files = [f for f in files if f.relative_to(root).as_posix() not in bad_paths]
    if not files:
        print(f"  [skip] no audio under {root}")
        return Counter()
    pc = cfg["prepare"]
    role = src["role"]
    excluded = cv_excluded_files(src)
    test_speakers = set(src.get("test_speakers", []))
    rng = np.random.default_rng(0)
    files = [files[i] for i in rng.permutation(len(files))]  # random subset if capped
    max_items = src.get("max_items")
    max_secs = src.get("max_hours", 1e9) * 3600
    max_clip = int(pc["max_clip_sec"] * SR)
    stats, secs = Counter(), 0.0
    for f in files:
        if f.name in excluded:
            stats["excluded_text"] += 1
            continue
        if max_items and sum(stats[k] for k in stats if "/" in k) >= max_items:
            break
        if secs >= max_secs:
            break
        try:
            x = load_audio(f, channel=src.get("channel"))
        except Exception as ex:
            stats["decode_error"] += 1
            if stats["decode_error"] <= 3:
                print(f"    could not read {f}: {ex}")
            continue
        if len(x) < int(0.1 * SR):
            continue
        spk = f.parent.name if src.get("speaker_from") == "parent_dir" else ""
        key = f"{src['name']}|{spk}" if spk else f"{src['name']}|{f.relative_to(root)}"
        split = choose_split(key, src.get("split", "auto"), pc["val_fraction"], pc["test_fraction"])
        if f.parent.name in test_speakers:  # whole voices held out for test (folder = voice)
            split = "test"
            stats["forced_test_speaker"] += 1
        meta = dict(source=src["name"], speaker=spk, name=str(f.relative_to(root)))
        if role == "rir":
            pk = int(np.argmax(np.abs(x)))
            x = x[max(0, pk - 16): pk + int(1.0 * SR)]       # direct path first, max 1 s
            x = x / (np.abs(x).max() + 1e-9)
            wr.add(role, split, x, **meta)
        elif role in ("positive", "confusable", "negative"):
            x = x[:max_clip]
            ww = active_bounds(x) if role == "positive" else None
            wr.add(role, split, x, ww, **meta)
        else:  # long audio: speech / noise -> chunk
            for i in range(0, len(x), max_clip):
                seg = x[i:i + max_clip]
                if len(seg) >= int(0.5 * SR):
                    wr.add(role, split, seg, **meta)
        secs += len(x) / SR
        stats[f"{role}/{split}"] += 1
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--only", nargs="*", help="process only these source names (others are dropped!)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out = Path(cfg["paths"]["prepared"])
    out.mkdir(parents=True, exist_ok=True)
    for p in out.glob("*_*.*"):
        if not p.name.startswith("mined_"):   # keep mined negatives across rebuilds
            p.unlink()
    wr = Writers(out)
    for src in cfg["sources"]:
        if args.only and src["name"] not in args.only:
            continue
        if not Path(src["path"]).exists():
            print(f"[{src['name']}] path not found, skipping: {src['path']}")
            continue
        print(f"[{src['name']}] {src['type']} <- {src['path']}")
        fn = do_hf_parquet if src["type"] == "hf_parquet" else do_wav_dir
        st = fn(src, wr, cfg)
        print(f"  -> {dict(st)}")
    wr.close()
    print("\nPrepared pools (hours):")
    for (role, split), s in sorted(wr.secs.items()):
        print(f"  {role:<11} {split:<5} {s / 3600:8.2f} h   items={len(wr.get(role, split))}")
    if wr.secs.get(("positive", "train"), 0) == 0:
        print("\n!! No training positives found — check the source paths in the config.")


if __name__ == "__main__":
    main()

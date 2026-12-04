"""Download the public data the config expects (run once, on your machine).

    python scripts/download_data.py --hf --rirs --esc50          # ~5 GB, recommended minimum
    python scripts/download_data.py --musan                      # +11 GB noise/music/speech
    # gated / private HF datasets: set HF_TOKEN first (PowerShell: $env:HF_TOKEN="hf_...")
    python scripts/download_data.py --hf --hf-repos KaniTTS-research-team/wake-word-metadata-akylai-dataset-v2 Simonlob/Wake_word_Akylai

Common Voice Kyrgyz must be downloaded by hand (accept the terms):
    https://datacollective.mozillafoundation.org  -> "Common Voice Scripted Speech - Kyrgyz"
    extract so that data/raw/common_voice_ky/clips/*.mp3 and data/raw/common_voice_ky/validated.tsv exist.
"""
from __future__ import annotations

import argparse
import os
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

RAW = Path("data/raw")
URLS = {
    "rirs": ("https://www.openslr.org/resources/28/rirs_noises.zip", RAW),
    "musan": ("https://www.openslr.org/resources/17/musan.tar.gz", RAW),
    "esc50": ("https://github.com/karolpiczak/ESC-50/archive/master.zip", RAW),
}


def fetch(url: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    f = dest / url.split("/")[-1]
    if f.exists():
        print(f"  already downloaded: {f}")
        return f
    print(f"  downloading {url}")

    def hook(b, bs, total):
        if total > 0 and b % 200 == 0:
            print(f"\r  {min(100, b * bs * 100 / total):5.1f}%", end="", flush=True)
    tmp = f.with_suffix(f.suffix + ".part")
    urllib.request.urlretrieve(url, tmp, hook)
    tmp.rename(f)
    print()
    return f


def extract(f: Path, dest: Path):
    print(f"  extracting {f.name} -> {dest}")
    if f.suffix == ".zip":
        with zipfile.ZipFile(f) as z:
            for m in z.namelist():
                if m.startswith("/") or ".." in Path(m).parts:
                    raise RuntimeError(f"unsafe path in archive: {m}")
            z.extractall(dest)
    else:
        with tarfile.open(f) as t:
            kw = {"filter": "data"} if sys.version_info >= (3, 12) else {}
            t.extractall(dest, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--hf-repos", nargs="*", default=["KaniTTS-research-team/wake-word-metadata-akylai-dataset-v2"])
    ap.add_argument("--rirs", action="store_true")
    ap.add_argument("--musan", action="store_true")
    ap.add_argument("--esc50", action="store_true")
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args()
    if args.hf:
        from huggingface_hub import snapshot_download
        tok = os.environ.get("HF_TOKEN")
        for repo in args.hf_repos:
            dest = RAW / "hf" / repo.split("/")[-1]
            print(f"[hf] {repo} -> {dest}")
            snapshot_download(repo, repo_type="dataset", local_dir=str(dest), token=tok)
    for key in ("rirs", "musan", "esc50"):
        if getattr(args, key):
            url, dest = URLS[key]
            print(f"[{key}]")
            f = fetch(url, dest)
            extract(f, dest)
            if not args.keep_archives:
                f.unlink()
    if not any([args.hf, args.rirs, args.musan, args.esc50]):
        ap.print_help()
    cv = RAW / "common_voice_ky" / "clips"
    if not cv.exists():
        print("\nNOTE: Common Voice Kyrgyz not found at", cv, "— see the instructions at the top of this file.")


if __name__ == "__main__":
    main()

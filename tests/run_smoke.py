"""One-command check that everything works on your machine (~3 min on GPU, ~15 on CPU):

    python tests/run_smoke.py

Runs the full pipeline on a tiny FAKE dataset: make data -> prepare -> train -> mine ->
fine-tune -> evaluate -> export ONNX -> runtime detector. The numbers mean nothing;
it only proves the code runs. Add  --old path/to/akylay_kws_V_1.pth  to also check the
old-model baseline loads.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*cmd):
    print("\n$ " + " ".join(map(str, cmd)), flush=True)
    r = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT)
    if r.returncode:
        sys.exit(f"FAILED: {' '.join(map(str, cmd))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=None)
    a = ap.parse_args()
    for d in ["tests/fake", "tests/fake_prepared", "tests/runs", "tests/reports", "tests/export"]:
        shutil.rmtree(ROOT / d, ignore_errors=True)
    cfg = "tests/smoke.yaml"
    run("tests/make_fake_data.py", "--out", "tests/fake")
    run("scripts/prepare_data.py", "--config", cfg)
    run("scripts/train.py", "--config", cfg, "--run", "smoke")
    run("scripts/mine_hard_negatives.py", "--config", cfg, "--ckpt", "tests/runs/smoke/best.pt", "--thr", "0.2")
    run("scripts/train.py", "--config", cfg, "--run", "smoke_v2", "--init", "tests/runs/smoke/best.pt", "--steps", "150")
    models = ["tests/runs/smoke/best.pt", "tests/runs/smoke_v2/best.pt"] + ([f"old:{a.old}"] if a.old else [])
    run("scripts/evaluate.py", "--config", cfg, "--models", *models, "--out", "tests/reports/smoke")
    run("scripts/export_onnx.py", "--ckpt", "tests/runs/smoke_v2/best.pt", "--out", "tests/export/akylai.onnx",
        "--threshold-from", "tests/reports/smoke/results.json")
    code = ("import sys, numpy as np; sys.path.insert(0, 'runtime'); from detector import WakeWordDetector; "
            "d = WakeWordDetector('tests/export/akylai.onnx'); "
            "[d.process(np.zeros(1280, np.float32)) for _ in range(30)]; print('detector OK, score', d.last_score)")
    run("-c", code)
    print("\nSMOKE TEST PASSED — see tests/reports/smoke/report.md")


if __name__ == "__main__":
    main()

"""Export a checkpoint to ONNX: input = raw audio float32 [batch, 24000] (16 kHz, -1..1),
output = wake probability [batch]. Writes <out>.json next to it with window/hop/threshold.

    python scripts/export_onnx.py --ckpt runs/akylai_v2/best.pt --out export/akylai.onnx \
        --threshold-from reports/v2/results.json --fa-target 0.5
    # optional int8 (smaller/faster on ARM; check the score diff it prints):
    python scripts/export_onnx.py ... --int8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from akylai_wake.audio import i16_to_f32  # noqa: E402
from akylai_wake.model import ProbWrapper, load_checkpoint  # noqa: E402
from akylai_wake.pools import Pool  # noqa: E402


def pick_threshold(args, ck):
    if args.threshold is not None:
        return float(args.threshold), "manual"
    if args.threshold_from:
        res = json.load(open(args.threshold_from, encoding="utf-8"))
        r = next((v for k, v in res.items() if Path(k).resolve() == Path(args.ckpt).resolve()), None)
        r = r or next(iter(res.values()))
        for op in r["operating_points"]:
            if op["target"] == f"fa={args.fa_target}":
                return op["threshold"], f"{args.threshold_from} @ {args.fa_target} FA/h"  # видно, по какому сплиту
    v = ck.get("val", {})
    if "thr_at_target" in v:
        return v["thr_at_target"], "validation @ target FA/h"
    return 0.5, "default"


def calib_batches(cfg, W, n=200):
    root = cfg["paths"]["prepared"]
    rng = np.random.default_rng(0)
    out = []
    for role in ("positive", "speech", "noise", "confusable"):
        P = Pool(root, role, "train")
        for _ in range(n // 4 if len(P) else 0):
            out.append(i16_to_f32(P.random_crop(rng, W))[None])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="export/akylai.onnx")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--threshold-from", default=None, help="results.json from evaluate.py")
    ap.add_argument("--fa-target", type=float, default=0.5)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    model, ck = load_checkpoint(args.ckpt, "cpu")
    cfg = ck["config"]
    sr = cfg["sample_rate"]
    W, hop = int(cfg["window_sec"] * sr), int(cfg["hop_sec"] * sr)
    wrap = ProbWrapper(model).eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(2, W) * 0.05
    torch.onnx.export(wrap, dummy, str(out), input_names=["audio"], output_names=["prob"],
                      dynamic_axes={"audio": {0: "batch"}, "prob": {0: "batch"}}, opset_version=args.opset,
                      dynamo=False)

    import onnxruntime as ort
    test = torch.randn(8, W) * torch.logspace(-3, -0.5, 8)[:, None]
    ref = wrap(test).detach().numpy()
    got = ort.InferenceSession(str(out)).run(None, {"audio": test.numpy()})[0]
    print(f"exported {out}  ({out.stat().st_size / 1024:.0f} KB)  max |torch-onnx| = {np.abs(ref - got).max():.2e}")

    final = out
    if args.int8:
        from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
        from onnxruntime.quantization.shape_inference import quant_pre_process

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.it = iter(calib_batches(cfg, W))

            def get_next(self):
                b = next(self.it, None)
                return None if b is None else {"audio": b}

        pre = out.with_suffix(".pre.onnx")
        quant_pre_process(str(out), str(pre))
        q = out.with_name(out.stem + "_int8.onnx")
        quantize_static(str(pre), str(q), Reader(), weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                        per_channel=True, nodes_to_exclude=[n.name for n in __import__("onnx").load(str(pre)).graph.node
                                                            if n.op_type in ("Log", "Sigmoid")])
        pre.unlink(missing_ok=True)
        gq = ort.InferenceSession(str(q)).run(None, {"audio": test.numpy()})[0]
        print(f"int8: {q} ({q.stat().st_size / 1024:.0f} KB)  max |fp32-int8| = {np.abs(got - gq).max():.3f} "
              "(if > ~0.05, re-run the benchmark on the int8 file before shipping it)")
        final = q

    thr, how = pick_threshold(args, ck)
    meta = {"model": final.name, "sample_rate": sr, "window_samples": W, "hop_samples": hop,
            "threshold": thr, "threshold_source": how,
            "min_consecutive": cfg["detect"]["min_consecutive"], "refractory_sec": cfg["detect"]["refractory_sec"],
            "trained_steps": ck.get("step"), "val": ck.get("val")}
    for p in {out, final}:
        json.dump(meta, open(p.with_suffix(".json"), "w"), indent=1)
    print(f"threshold {thr:.4f} ({how}) -> {final.with_suffix('.json')}")


if __name__ == "__main__":
    main()

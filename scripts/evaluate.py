"""Benchmark one or more models on held-out (test) data and write a report.

    python scripts/evaluate.py --config configs/default.yaml \
        --models runs/akylai_v2/best.pt  old:path/to/akylay_kws_V_1.pth  oww:path/to/akylai_real.onnx \
        --out reports/v2_vs_old

Model specs:  *.pt (our checkpoint) | *.onnx (our export) | old:<pth> | oww:<onnx>
Extra test material (optional, never used in training):
    --pos-dir   folder of real "Akylai" recordings (whole word in each file)
    --neg-dir   folder of long audio WITHOUT the wake word (TV, radio, office, device ambient)
    --conf-dir  folder of confusable words; file name prefix before the last "_" = word

What is measured (same streaming logic as the device: score every 80 ms,
fire after `min_consecutive` frames above threshold, then `refractory_sec` pause):
    * false accepts per hour (FA/h) on long negative audio
    * recall: each test "Akylai" is embedded in 4 s of background at several SNRs
    * confusable trigger rate: % of similar words that wake the model
    * recall per data source (e.g. device recordings vs dataset)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from akylai_wake.audio import active_bounds, i16_to_f32, list_audio, load_audio  # noqa: E402
from akylai_wake.baselines import OldCRNNScorer, OnnxScorer, OWWScorer  # noqa: E402
from akylai_wake.model import load_checkpoint  # noqa: E402
from akylai_wake.pools import Pool  # noqa: E402
from akylai_wake.streaming import (TorchScorer, build_sessions, detect,  # noqa: E402
                                   fa_per_hour, recall_at, score_long, segments_stream,
                                   sweep_thresholds)


def make_scorer(spec: str, cfg: dict, device: str):
    W, hop = int(cfg["window_sec"] * cfg["sample_rate"]), int(cfg["hop_sec"] * cfg["sample_rate"])
    if spec.startswith("old:"):
        s = OldCRNNScorer(spec[4:], device)
        s.label = f"old_crnn ({Path(spec[4:]).name})"
    elif spec.startswith("oww:"):
        s = OWWScorer(spec[4:])
        s.label = f"openwakeword ({Path(spec[4:]).name})"
    elif spec.endswith(".onnx"):
        s = OnnxScorer(spec)
        s.label = f"onnx ({Path(spec).name})"
    else:
        model, ck = load_checkpoint(spec, device)
        s = TorchScorer(model, W, hop, device)
        s.label = f"{Path(spec).parent.name}/{Path(spec).name} (step {ck.get('step')})"
    return s


def word_of(name: str) -> str:
    stem = Path(name).stem
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    return stem.rstrip("0123456789") or stem  # 'Кулай2' -> 'Кулай'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--pos-dir", nargs="*", default=[])
    ap.add_argument("--neg-dir", nargs="*", default=[])
    ap.add_argument("--conf-dir", nargs="*", default=[])
    ap.add_argument("--channel", type=int, default=None, help="channel for multichannel extra files")
    ap.add_argument("--out", default="reports/eval")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    ec, sr = cfg["eval"], cfg["sample_rate"]
    hop = int(cfg["hop_sec"] * sr)
    root = cfg["paths"]["prepared"]
    det = dict(min_consecutive=cfg["detect"]["min_consecutive"],
               refractory=int(cfg["detect"]["refractory_sec"] / cfg["hop_sec"]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------- test material ----------
    P = Pool(root, "positive", args.split)
    pos, pos_src = [], []
    for i in range(len(P)):
        s, e = P.word(i)
        x = i16_to_f32(P.get(i))
        pos.append((x, max(0, s), e if e > 0 else len(x)))
        pos_src.append(P.meta[i].get("source", "?") if P.meta else "?")
    for d in args.pos_dir:
        for f in list_audio(d):
            x = load_audio(f, channel=args.channel)
            s, e = active_bounds(x)
            pos.append((x, s, e))
            pos_src.append(f"dir:{Path(d).name}")
    neg_parts = [Pool(root, r, args.split).concat(ec["max_negative_hours"] * 3600 / 3, seed=7)
                 for r in ("speech", "noise", "negative")]
    for d in args.neg_dir:
        for f in list_audio(d):
            neg_parts.append((np.clip(load_audio(f, channel=args.channel), -1, 1) * 32767).astype(np.int16))
    neg = np.concatenate([n for n in neg_parts if len(n)] or [np.zeros(sr, np.int16)])
    bg = np.concatenate([n for n in (Pool(root, "speech", args.split).concat(3600, seed=3),
                                     Pool(root, "noise", args.split).concat(3600, seed=4)) if len(n)]
                        or [np.zeros(sr, np.int16)])
    bgf = i16_to_f32(bg)
    C = Pool(root, "confusable", args.split)
    conf, conf_words = [], []
    for i in range(len(C)):
        conf.append(i16_to_f32(C.get(i)))
        conf_words.append(word_of(C.meta[i].get("name", str(i))) if C.meta else str(i))
    for d in args.conf_dir:
        for f in list_audio(d):
            conf.append(load_audio(f, channel=args.channel))
            conf_words.append(word_of(f.name))
    conf_stream, conf_bounds = segments_stream(conf)
    sessions = {str(c): build_sessions(pos, bgf, c, hop, sr, ec["session_context_sec"], seed=11)
                for c in ec["snr_conditions"]}
    neg_h = len(neg) / sr / 3600
    print(f"test material: {len(pos)} positives, {neg_h:.2f} h negatives, {len(conf)} confusables")
    if len(pos) == 0:
        sys.exit("no test positives — check the 'test' split or pass --pos-dir")

    thr = sweep_thresholds()
    results = {}
    for spec in args.models:
        sc = make_scorer(spec, cfg, args.device)
        print(f"\n=== {sc.label}")
        neg_s = score_long(sc, neg)
        fa = fa_per_hour(neg_s, hop, thr, **det)
        rec, sess_scores = {}, {}
        for c, (stream, targets) in sessions.items():
            sess_scores[c] = score_long(sc, stream)
            rec[c] = recall_at(sess_scores[c], targets, thr, **det)
        rec_mean = np.mean(np.stack(list(rec.values())), axis=0)
        conf_s = score_long(sc, conf_stream) if len(conf) else np.zeros(0)

        def conf_hits(t):
            ev = detect(conf_s, t, **det) * hop
            return [bool(np.any((ev >= a) & (ev < b))) for a, b in conf_bounds]

        r = {"label": sc.label, "negative_hours": neg_h, "thresholds": thr.tolist(), "fa_per_hour": fa.tolist(),
             "recall": {c: v.tolist() for c, v in rec.items()}, "operating_points": []}
        ops = [("fa", t) for t in ec["fa_targets"]] + [("thr", 0.5), ("thr", 0.9)]
        for kind, v in ops:
            if kind == "fa":
                ok = np.flatnonzero(fa <= v)
                i = int(ok[0]) if len(ok) else len(thr) - 1
            else:
                i = int(np.argmin(np.abs(thr - v)))
            hits = conf_hits(thr[i]) if len(conf) else []
            op = {"target": f"{kind}={v}", "threshold": float(thr[i]), "fa_per_hour": float(fa[i]),
                  "recall_mean": float(rec_mean[i]), **{f"recall_{c}": float(rec[c][i]) for c in rec},
                  "confusable_trigger": float(np.mean(hits)) if hits else None}
            # per-source recall (clean condition) and per-word confusable rates
            c0 = list(sessions)[0]
            targets = sessions[c0][1]
            ev = detect(sess_scores[c0], thr[i], **det)
            by_src = defaultdict(list)
            for (lo, hi), src in zip(targets, pos_src):
                by_src[src].append(bool(np.any((ev >= lo) & (ev <= hi))))
            op["recall_by_source_clean"] = {k: float(np.mean(v)) for k, v in by_src.items()}
            if hits:
                bw = defaultdict(list)
                for h, w in zip(hits, conf_words):
                    bw[w].append(h)
                op["confusable_by_word"] = dict(sorted(((w, float(np.mean(v))) for w, v in bw.items()),
                                                       key=lambda kv: -kv[1])[:15])
            r["operating_points"].append(op)
            print(f"  {op['target']:<8} thr={op['threshold']:.4f}  FA/h={op['fa_per_hour']:.2f}  "
                  f"recall={op['recall_mean']:.3f}  "
                  + "  ".join(f"{c}:{op[f'recall_{c}']:.2f}" for c in rec)
                  + (f"  confusable={op['confusable_trigger']:.3f}" if hits else ""))
        results[spec] = r

    json.dump(results, open(out / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_report(results, cfg, out, neg_h, len(pos), len(conf))
    print(f"\nreport: {out / 'report.md'}")


def write_report(results, cfg, out: Path, neg_h, n_pos, n_conf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for spec, r in results.items():
        fa = np.array(r["fa_per_hour"])
        miss = 1 - np.mean(np.stack([np.array(v) for v in r["recall"].values()]), axis=0)
        o = np.argsort(fa)
        ax.plot(np.maximum(fa[o], 1e-2), miss[o] * 100, label=r["label"], lw=2)
    ax.set_xscale("log")
    ax.set_xlabel("false accepts per hour (log)")
    ax.set_ylabel("miss rate %, averaged over noise conditions")
    ax.set_title("Detection trade-off (lower-left is better)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "det.png", dpi=130)

    L = [f"# Akylai wake-word benchmark\n",
         f"Test material: **{n_pos}** wake-word utterances (each tested in "
         f"{', '.join(map(str, cfg['eval']['snr_conditions']))} dB background), "
         f"**{neg_h:.2f} h** of audio without the wake word, **{n_conf}** confusable utterances.  ",
         f"Detection: fire after {cfg['detect']['min_consecutive']} consecutive 80 ms frames above "
         f"threshold, {cfg['detect']['refractory_sec']} s refractory.\n",
         "![DET](det.png)\n"]
    for spec, r in results.items():
        L.append(f"## {r['label']}\n")
        conds = list(r["recall"].keys())
        L.append("| operating point | threshold | FA/h | recall (mean) | " + " | ".join(f"recall {c}" for c in conds)
                 + " | confusables firing |")
        L.append("|" + "---|" * (5 + len(conds)))
        for op in r["operating_points"]:
            cf = "–" if op["confusable_trigger"] is None else f"{op['confusable_trigger'] * 100:.1f}%"
            L.append(f"| {op['target']} | {op['threshold']:.4f} | {op['fa_per_hour']:.2f} | "
                     f"{op['recall_mean'] * 100:.1f}% | "
                     + " | ".join(f"{op[f'recall_{c}'] * 100:.1f}%" for c in conds) + f" | {cf} |")
        op = r["operating_points"][min(1, len(r["operating_points"]) - 1)]
        L.append(f"\nAt **{op['target']}** — recall by source (clean): "
                 + ", ".join(f"{k}: {v * 100:.1f}%" for k, v in op["recall_by_source_clean"].items()))
        if op.get("confusable_by_word"):
            top = [f"{w} {v * 100:.0f}%" for w, v in op["confusable_by_word"].items() if v > 0]
            L.append("  \nMost-triggering confusable words: " + (", ".join(top) if top else "none fired"))
        L.append("")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Train the Akylai wake-word model.

    python scripts/train.py --config configs/default.yaml --run akylai_v1
    # after hard-negative mining, fine-tune:
    python scripts/train.py --config configs/default.yaml --run akylai_v2 --init runs/akylai_v1/best.pt --steps 15000

Checkpoint selection = best recall (averaged over noise conditions) at the
target false-alarm rate on held-out validation audio — not plain accuracy,
which is meaningless for wake words.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from akylai_wake.audio import i16_to_f32  # noqa: E402
from akylai_wake.augment import GPUAugment  # noqa: E402
from akylai_wake.dataset import CATS, WakeWindowDataset  # noqa: E402
from akylai_wake.model import build_model  # noqa: E402
from akylai_wake.pools import Pool  # noqa: E402
from akylai_wake.streaming import (TorchScorer, build_sessions, detect,  # noqa: E402
                                   fa_per_hour, recall_at, segments_stream,
                                   sweep_thresholds)


def load_rirs(root, split="train", max_len=16000):
    P = Pool(root, "rir", split)
    if len(P) == 0:
        return None
    out = torch.zeros(len(P), max_len)
    for i in range(len(P)):
        h = i16_to_f32(P.get(i))[:max_len]
        out[i, :len(h)] = torch.from_numpy(h)
    return out


class Validator:
    """Fixed validation material, built once."""

    def __init__(self, cfg, minutes_neg=60, max_pos=600):
        root = cfg["paths"]["prepared"]
        sr, self.hop = cfg["sample_rate"], int(cfg["hop_sec"] * cfg["sample_rate"])
        split = "val"
        P = Pool(root, "positive", split)
        if len(P) == 0:
            print("!! no positive_val pool — validating on TRAIN positives (optimistic numbers)")
            P = Pool(root, "positive", "train")
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(P))[:max_pos]
        pos = []
        for i in idx:
            x = i16_to_f32(P.get(int(i)))
            s, e = P.word(int(i))
            pos.append((x, max(s, 0), e if e > 0 else len(x)))
        bg_parts = [Pool(root, r, split).concat(minutes_neg * 30) for r in ("speech", "noise")]
        bg = np.concatenate([b for b in bg_parts if len(b)] or [np.zeros(1, np.int16)])
        bgf = i16_to_f32(bg)
        self.sessions = {}
        for snr in ["clean", 10, 0]:
            self.sessions[str(snr)] = build_sessions(pos, bgf, snr, self.hop, sr, seed=1)
        neg = [Pool(root, r, split).concat(minutes_neg * 60 / 3) for r in ("speech", "noise", "negative")]
        self.neg = i16_to_f32(np.concatenate([n for n in neg if len(n)] or [np.zeros(sr, np.int16)]))
        C = Pool(root, "confusable", split)
        self.conf, self.conf_bounds = segments_stream([i16_to_f32(C.get(i)) for i in range(min(len(C), 1500))])
        self.det = dict(min_consecutive=cfg["detect"]["min_consecutive"],
                        refractory=int(cfg["detect"]["refractory_sec"] / cfg["hop_sec"]))
        self.target = cfg["train"]["target_fa_per_hour"]
        print(f"validation: {len(pos)} positives x {len(self.sessions)} conditions, "
              f"{len(self.neg) / sr / 3600:.2f} h negatives, {len(self.conf_bounds)} confusables")

    def run(self, scorer) -> dict:
        thr = sweep_thresholds()
        neg_s = scorer.score(self.neg)
        fa = fa_per_hour(neg_s, self.hop, thr, **self.det)
        ok = np.flatnonzero(fa <= self.target)
        t_idx = ok[0] if len(ok) else len(thr) - 1
        m = {"thr_at_target": float(thr[t_idx]), "fa_at_target": float(fa[t_idx])}
        recs = []
        for k, (stream, targets) in self.sessions.items():
            r = recall_at(scorer.score(stream), targets, thr, **self.det)
            m[f"recall_{k}"] = float(r[t_idx])
            recs.append(r[t_idx])
        m["recall_mean"] = float(np.mean(recs))
        if len(self.conf_bounds):
            cs = scorer.score(self.conf)
            for name, t in (("0.5", 0.5), ("target", thr[t_idx])):
                ev = detect(cs, t, **self.det) * self.hop
                hit = sum(1 for a, b in self.conf_bounds if np.any((ev >= a) & (ev < b)))
                m[f"confusable_trigger_{name}"] = hit / len(self.conf_bounds)
        return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", default="akylai_v1")
    ap.add_argument("--init", default=None, help="checkpoint to start from (fine-tuning)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    tc = cfg["train"]
    if args.steps:
        tc["steps"] = args.steps
    init = args.init or tc.get("init_from")
    run = Path(cfg["paths"]["runs"]) / args.run
    run.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(run / "config.yaml", "w", encoding="utf-8"), allow_unicode=True)
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    dev = torch.device(args.device)
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

    ds = WakeWindowDataset(cfg, "train", seed=tc["seed"])
    print("sampling:", {c: round(float(p), 3) for c, p in zip(ds.cats, ds.probs)})
    nw = tc["num_workers"]
    dl = DataLoader(ds, batch_size=tc["batch_size"], num_workers=nw, pin_memory=dev.type == "cuda",
                    persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None)
    aug = GPUAugment(cfg, load_rirs(cfg["paths"]["prepared"]), dev)
    model = build_model(cfg).to(dev)
    if init:
        ck = torch.load(init, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"initialised from {init}")
    print(f"params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    total, warm = tc["steps"], max(1, int(tc["steps"] * tc["warmup_frac"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    use_amp = tc["amp"] and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    cw = torch.tensor([cfg["loss_weight"].get(c, 1.0) for c in CATS], device=dev)
    smooth = tc["pos_label_smoothing"]

    val = Validator(cfg)
    W, hop = int(cfg["window_sec"] * cfg["sample_rate"]), int(cfg["hop_sec"] * cfg["sample_rate"])
    best, hist = -1.0, []
    t0, it = time.time(), iter(dl)
    run_loss, run_n = 0.0, 0
    for step in range(1, total + 1):
        model.train()
        x16, bg, bg2, hb, hb2, y, c = next(it)
        y, c = y.to(dev), c.to(dev)
        with torch.no_grad():
            x = aug(x16, bg, bg2, hb, hb2, y)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
        target = y * (1 - smooth)
        loss = (F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none") * cw[c]).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += loss.item()
        run_n += 1
        if step % 100 == 0:
            el = time.time() - t0
            print(f"step {step:6d}/{total}  loss {run_loss / run_n:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{step * tc['batch_size'] / el:.0f} ex/s", flush=True)
            run_loss, run_n = 0.0, 0
        if step % tc["eval_every"] == 0 or step == total:
            model.eval()
            m = val.run(TorchScorer(model, W, hop, dev))
            m["step"] = step
            hist.append(m)
            print("  VAL " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()), flush=True)
            ck = {"model": model.state_dict(), "config": cfg, "step": step, "val": m}
            torch.save(ck, run / "last.pt")
            if m["recall_mean"] > best:
                best = m["recall_mean"]
                torch.save(ck, run / "best.pt")
                print(f"  ** new best recall@{cfg['train']['target_fa_per_hour']}FA/h = {best:.3f}")
            json.dump(hist, open(run / "history.json", "w"), indent=1)
    print(f"done. best recall_mean={best:.3f}  -> {run / 'best.pt'}")


if __name__ == "__main__":
    main()

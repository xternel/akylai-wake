"""Проверка разметки через распознавание речи akylai.com (POST /stt, docs/akylai_api.md).

Клипы склеиваются в длинные файлы (пауза между клипами), файл распознаётся одним заданием,
сегменты транскрипта раскладываются обратно по клипам по времени. STT тарифицируется целыми
минутами на задание (отдельная квота), поэтому файлы длинные, а не по одному клипу.

Ключ берётся только из .env (через akylai_gen.load_key): не печатается и никуда не пишется.

    python scripts/akylai_stt_check.py validate      # 14 размеченных вами клипов из data/listen_shared/lowscore_*
"""
import io
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import akylai_gen as g  # load_key, api, BASE, USER_AGENT

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
GAP_S = 1.5  # тишина между клипами в склейке
LEAD_S = 0.5

# Разметка на слух: (что услышано, есть ли «Акылай»). Порядок = lowscore_00 … lowscore_13.
TRUTH = [
    ("Эй включи музыку", False), ("Эй включи музыку", False), ("Привет А..а", False), ("Мына Акылай а", True),
    ("Быыыыы", False), ("Акыла", None), ("Эй Акылай угуп жатасынба", True), ("Э", False),
    ("Привет Акылай а", True), ("Акылай сколько времени", True), ("Акылай сколько времени", True),
    ("Привет Акылай", True), ("Акылай жарыкты куйгуз", True), ("Акылай токтот", True),
]


# STT пишет кыргызскую речь то кыргызскими, то казахскими буквами («ақылай», «ахылай»): приводим к одному виду
CHAR_MAP = str.maketrans({"қ": "к", "ғ": "г", "ң": "н", "ү": "у", "ұ": "у", "ө": "о", "і": "и", "ә": "а", "һ": "х", "ё": "е"})


def norm(text):
    return re.sub(r"[^\w\s]", " ", text.lower().translate(CHAR_MAP)).split()


def has_akylai(text, thr=0.85):
    """Есть ли в тексте «акылай» (с допуском на опечатки распознавания, казахские буквы и разрыв на два слова)."""
    toks = [t.replace("х", "к") for t in norm(text)]  # «ахылай» -> «акылай»
    if "акылай" in "".join(toks):
        return True
    cands = toks + [a + b for a, b in zip(toks, toks[1:])]
    return any(SequenceMatcher(None, c, "акылай").ratio() >= thr for c in cands)


def build_batch(clips):
    """clips: список numpy float32 (16 кГц). Возвращает (wav-байты, [(начало_мс, конец_мс), ...])."""
    parts, spans, pos = [np.zeros(int(LEAD_S * SR), np.float32)], [], int(LEAD_S * SR)
    for x in clips:
        spans.append((1000 * pos // SR, 1000 * (pos + len(x)) // SR))
        parts += [x, np.zeros(int(GAP_S * SR), np.float32)]
        pos += len(x) + int(GAP_S * SR)
    buf = io.BytesIO()
    sf.write(buf, np.concatenate(parts), SR, format="WAV", subtype="PCM_16")
    return buf.getvalue(), spans


def multipart(fields, files):
    boundary = "----akylai" + uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, (fname, ctype, data) in files.items():
        out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{fname}"\r\n'
                   f"Content-Type: {ctype}\r\n\r\n".encode() + data + b"\r\n")
    out.append(f"--{boundary}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={boundary}"


def stt(key, wav, language, name="batch.wav", retries=3, wait_s=1800):
    """Одно задание STT. Возвращает result задания (text, segments, ...). Ключ идемпотентности один на все повторы."""
    body, ctype = multipart({"language": language}, {"file": (name, "audio/wav", wav)})
    idem = str(uuid.uuid4())
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(g.BASE + "/stt", data=body, method="POST")
            req.add_header("Authorization", f"Bearer {key}")
            req.add_header("User-Agent", g.USER_AGENT)
            req.add_header("Content-Type", ctype)
            req.add_header("Idempotency-Key", idem)
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    status, j = r.status, g.json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as e:
                status, j = e.code, g.json.loads(e.read() or b"{}")
                if status == 429:
                    time.sleep(int(e.headers.get("Retry-After", "10")))
                    continue
                if status in (401, 402, 403):
                    raise g.Fatal(f"{status} {j.get('error', {}).get('code')}")
                if status >= 500:
                    time.sleep(10 * attempt)
                    continue
                raise g.Fatal(f"STT отклонён: {status} {j.get('error', {}).get('code')}")
            t0 = time.time()
            while j.get("status") not in ("succeeded", "failed") and time.time() - t0 < wait_s:
                time.sleep(5)
                _, j, _ = g.api(g.BASE, key, "GET", f"/jobs/{j['id']}")
            if j.get("status") != "succeeded":
                raise g.Fatal(f"STT-задание: {(j.get('error') or {}).get('code')}")
            return j["result"]
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(10 * attempt)
    raise g.Fatal("STT: не удалось после повторов")


def stt_minutes(key):
    status, me, _ = g.api(g.BASE, key, "GET", "/me")
    if status != 200:
        raise g.Fatal(f"/me ответил {status}")
    return me["usage"]["sttMinutes"]


def assign(segments, spans):
    """Раскладывает сегменты транскрипта по клипам: текст, флаг «сегмент накрывает несколько клипов»."""
    per = [[] for _ in spans]
    merged = [False] * len(spans)
    for s in segments:
        a, b = s["startMs"], s["endMs"]
        hit = [i for i, (c, d) in enumerate(spans) if min(b, d) - max(a, c) > 0.3 * (d - c) or min(b, d) - max(a, c) > 0.3 * (b - a)]
        for i in hit:
            per[i].append(s["text"])
            merged[i] = len(hit) > 1
    return [" ".join(p) for p in per], merged


def validate(key):
    files = sorted((ROOT / "data" / "listen_shared").glob("lowscore_*.wav"))
    assert len(files) == len(TRUTH) == 14, f"ожидал 14 клипов lowscore_*, нашёл {len(files)}"
    clips = [sf.read(p, dtype="float32")[0] for p in files]
    wav, spans = build_batch(clips)
    print(f"склейка: {len(wav) / 32000:.1f} с аудио, {len(clips)} клипов")
    before = stt_minutes(key)
    results = {}
    for lang in ("ky", "auto"):
        res = stt(key, wav, lang, f"validate_{lang}.wav")
        results[lang] = assign(res["segments"], spans)
        print(f"  язык={lang}: распознанный язык {res.get('detectedLanguage')}, сегментов {len(res['segments'])}")
    after = stt_minutes(key)
    print(f"минуты STT: было {before['used']}, стало {after['used']} (из {after['limit']}), израсходовано {after['used'] - before['used']}\n")

    print("№  | вы услышали → STT(ky) → STT(auto)  | есть «Акылай»: вы / ky / auto")
    ok = {lang: 0 for lang in results}
    n_eval = 0
    for i, (truth, has) in enumerate(TRUTH):
        row = [truth]
        flags = []
        for lang in ("ky", "auto"):
            text, merged = results[lang][0][i], results[lang][1][i]
            row.append(f"{text!r}{' [склеено]' if merged else ''}")
            flags.append(has_akylai(text))
            if has is not None:
                ok[lang] += flags[-1] == has
        n_eval += has is not None
        mark = "?" if has is None else ("да" if has else "нет")
        print(f"{i:02d} | {' → '.join(row)} | {mark} / {'да' if flags[0] else 'нет'} / {'да' if flags[1] else 'нет'}")
    for lang in ok:
        print(f"язык={lang}: правильно определено наличие «Акылай» в {ok[lang]} из {n_eval} клипов")


def load_cached(path):
    if not path.exists():
        return {}
    return {d["row"]: d for d in map(g.json.loads, path.read_text(encoding="utf-8").splitlines()) if d}


def run_batches(key, rows, load_clip, per_batch, gap, language, cache):
    """Распознаёт клипы пачками. rows: номера строк; load_clip(row) -> float32 16 кГц. Результат кэшируется по строкам."""
    global GAP_S
    GAP_S = gap
    done = load_cached(cache)
    todo = [r for r in rows if r not in done]
    print(f"клипов {len(rows)}; уже в кэше {len(rows) - len(todo)}; осталось {len(todo)}")
    for b in range(0, len(todo), per_batch):
        chunk = todo[b: b + per_batch]
        wav, spans = build_batch([load_clip(r) for r in chunk])
        t0 = time.time()
        res = stt(key, wav, language, f"batch_{b // per_batch}.wav")
        texts, merged = assign(res["segments"], spans)
        with open(cache, "a", encoding="utf-8") as f:
            for r, t, m in zip(chunk, texts, merged):
                f.write(g.json.dumps({"row": r, "text": t, "merged": m}, ensure_ascii=False) + "\n")
        print(f"  пачка {b // per_batch + 1}/{-(-len(todo) // per_batch)}: {len(chunk)} клипов, {len(wav) / 32000 / 60:.1f} мин аудио, "
              f"{time.time() - t0:.0f} с, склеенных клипов {sum(merged)}", flush=True)
    return load_cached(cache)


def write_csvs(name, rows, meta, res, expect_akylai):
    """name_stt.csv — все транскрипты; name_stt_exclude.csv — подозрительные; name_stt_review.csv — неоднозначные."""
    import csv
    out = ROOT / "data" / "meta"
    fields = ["file", "row", "label", "speaker", "text_expected", "stt_text", "merged", "has_akylai", "reasons"]
    flagged, review, allr = [], [], []
    for r in rows:
        d, m = res[r], meta[r]
        h = has_akylai(d["text"])
        reasons = []
        if d["merged"]:
            reasons.append("merged")
        elif expect_akylai and not d["text"].strip():
            reasons.append("stt_empty")
        elif expect_akylai and not h:
            reasons.append("stt_no_akylai")
        elif not expect_akylai and h:
            reasons.append("stt_has_akylai")
        row = {"file": m["file"], "row": m.get("row", r), "label": m["label"], "speaker": m.get("speaker_id") or m.get("speaker", ""), "text_expected": m.get("text", ""),
               "stt_text": d["text"], "merged": d["merged"], "has_akylai": h, "reasons": "+".join(reasons)}
        allr.append(row)
        if "merged" in reasons:
            review.append(row)
        elif reasons:
            flagged.append(row)
    for suffix, data in (("stt", allr), ("stt_exclude", flagged), ("stt_review", review)):
        with open(out / f"{name}_{suffix}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    return allr, flagged, review


def clones(key, per_batch, gap, dry):
    import csv

    import pyarrow.parquet as pq
    src = ROOT / "data" / "raw" / "shared" / "cloned.parquet"
    t = pq.read_table(src)
    meta = t.drop(["audio"]).to_pylist()
    for m in meta:
        m["file"] = src.name
    aud = t["audio"]
    excl = {int(r["row"]) for r in csv.DictReader(open(ROOT / "configs" / "exclusions" / "cloned_exclude.csv", encoding="utf-8"))}
    rows = [i for i, m in enumerate(meta) if m["label"] == 1 and i not in excl]
    load = lambda r: sf.read(io.BytesIO(aud[r].as_py()["bytes"]), dtype="float32")[0]
    total = sum(meta[r]["duration_ms"] for r in rows) / 1000 + len(rows) * gap
    print(f"cloned: позитивов {len(rows)}; склейка ≈ {total / 60:.0f} мин аудио ≈ {total / 60:.0f} мин STT (+до {-(-len(rows) // per_batch)} на округление)")
    if dry:
        return
    before = stt_minutes(key)
    res = run_batches(key, rows, load, per_batch, gap, "ky", ROOT / "data" / "meta" / "cloned_stt_cache.jsonl")
    after = stt_minutes(key)
    allr, flagged, review = write_csvs("cloned", rows, meta, res, expect_akylai=True)
    print(f"\nминуты STT: было {before['used']}, стало {after['used']} (из {after['limit']})")
    print(f"позитивов {len(allr)}: «Акылай» найден {sum(r['has_akylai'] for r in allr)}, не найден (кандидаты) {len(flagged)} "
          f"(из них пустой транскрипт {sum(r['reasons'] == 'stt_empty' for r in flagged)}), неоднозначных (склеено) {len(review)}")
    import collections as C
    by = C.Counter(r["speaker"] for r in flagged)
    print("кандидаты по голосам (топ-8):", by.most_common(8))
    print("файлы: data/meta/cloned_stt.csv (все), cloned_stt_exclude.csv (кандидаты), cloned_stt_review.csv (склеенные). В конфиг НЕ подключены.")


def v2neg(key, per_batch, gap, dry, reserve):
    """Негативы akylai_v2 (label 0, без плохих): ищем клипы, где STT слышит «Акылай» (возможная ошибка разметки)."""
    import csv

    import pyarrow.parquet as pq
    sys.path.insert(0, str(ROOT))
    from akylai_wake.audio import load_audio_bytes
    md = ROOT / "data" / "meta"
    bad = {(r["file"], int(r["row"])) for r in csv.DictReader(open(ROOT / "configs" / "exclusions" / "v2_bad.csv", encoding="utf-8"))}
    stats = [r for r in csv.DictReader(open(md / "v2_stats.csv", encoding="utf-8"))
             if r["label"] == "0" and (r["file"], int(r["row"])) not in bad]
    by_file = {}
    for r in stats:
        by_file.setdefault(r["file"], []).append(int(r["row"]))
    gid = lambda f, row: int(f[6:11]) * 100000 + row  # уникальный номер клипа: шард*100000 + строка
    meta = {gid(f, row): {"file": f, "row": row, "label": 0, "text": ""} for f, rows in by_file.items() for row in rows}
    dur = {gid(r["file"], int(r["row"])): float(r["dur_ms_audio"]) / 1000 for r in stats}

    def cost(rows):  # минут STT: аудио + паузы; верхняя оценка добавляет по минуте на округление каждого задания
        return (sum(dur[r] for r in rows) + len(rows) * gap) / 60

    jobs = sum(-(-len(v) // per_batch) for v in by_file.values())
    est, worst = cost(list(dur)), cost(list(dur)) + jobs
    q = stt_minutes(key)
    left, start_used = q["limit"] - q["used"], q["used"]
    print(f"негативов {len(dur)} в {len(by_file)} шардах, заданий {jobs}; STT ≈ {est:.0f} мин (худший случай {worst:.0f}); "
          f"остаток квоты {left}; после остаётся ≈ {left - est:.0f} (худший {left - worst:.0f}), резерв {reserve}")
    if left - worst < reserve:
        sys.exit("по расчёту резерв не сохраняется: проверьте сначала только хвост (клипы шарда 00007 с частотой 16 кГц)")
    if dry:
        return
    cache = md / "v2neg_stt_cache.jsonl"
    for f in sorted(by_file):
        rows = [gid(f, r) for r in by_file[f]]
        todo = [r for r in rows if r not in load_cached(cache)]
        if not todo:
            continue
        q = stt_minutes(key)
        rem = q["limit"] - q["used"]
        if rem - cost(todo) - -(-len(todo) // per_batch) < reserve:
            print(f"СТОП перед {f}: остаток {rem} мин, шард потребует ≈ {cost(todo):.0f}, резерв {reserve} не сохраняется")
            break
        print(f"\n{f}: {len(todo)} клипов", flush=True)
        aud = pq.read_table(ROOT / "data" / "raw" / "hf" / "akylai_v2" / "data" / f, columns=["audio"])["audio"]
        load = lambda gi, aud=aud: load_audio_bytes(aud[meta[gi]["row"]].as_py()["bytes"])
        run_batches(key, rows, load, per_batch, gap, "ky", cache)
        del aud
    res = load_cached(cache)
    done = [r for r in meta if r in res]
    after = stt_minutes(key)
    allr, flagged, review = write_csvs("v2neg", done, meta, res, expect_akylai=False)
    print(f"\nпроверено {len(done)} из {len(meta)}; минуты STT: было {start_used}, стало {after['used']} (из {after['limit']}, остаток {after['limit'] - after['used']})")
    print(f"STT слышит «Акылай» (кандидаты на ошибку разметки): {len(flagged)}; склеено (неоднозначно): {len(review)}")
    print("файлы: data/meta/v2neg_stt.csv (все), v2neg_stt_exclude.csv (кандидаты), v2neg_stt_review.csv (склеенные). В конфиг НЕ подключены.")


def synth(key, per_batch, gap, dry, model_path):
    """Новые позитивы akylai.com (data/raw/synth/positive): брак = STT не слышит «Акылай» И модель оценивает < 0.5."""
    import csv

    import torch
    sys.path.insert(0, str(ROOT))
    from akylai_wake.audio import load_audio
    from akylai_wake.model import build_model
    from akylai_wake.streaming import TorchScorer, build_sessions
    synth_dir = ROOT / "data" / "raw" / "synth"
    root = synth_dir / "positive"
    _, v, _ = g.api(g.BASE, key, "GET", "/voices?language=ky")
    voice_id = {x["dir"]: x["id"] for x in g.ordered_voices([x for x in v["voices"] if x.get("available") and x.get("type") == "system"])}
    text = {}
    if (synth_dir / "manifest.csv").exists():  # клипы первой, поклиповой версии скрипта
        for r in csv.DictReader(open(synth_dir / "manifest.csv", encoding="utf-8")):
            if r["role"] == "positive":
                text[(r["voice"], r["file"])] = r["text"]
    if (synth_dir / "requests_done_single.jsonl").exists():
        for d in map(g.json.loads, (synth_dir / "requests_done_single.jsonl").read_text(encoding="utf-8").splitlines()):
            if d.get("saved") and d.get("file"):
                text[(d["voice"], d["file"])] = d["unit"]
    paths = sorted(root.glob("*/akylai_*.wav"))
    dur = [sf.info(p).duration for p in paths]
    print(f"позитивов {len(paths)} у {len({p.parent.name for p in paths})} голосов; склейка ≈ {(sum(dur) + len(paths) * gap) / 60:.0f} мин STT")
    if dry:
        return
    before = stt_minutes(key)
    res = run_batches(key, list(range(len(paths))), lambda i: load_audio(paths[i]), per_batch, gap, "ky", ROOT / "data" / "meta" / "synth_stt_cache.jsonl")
    after = stt_minutes(key)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(model_path, map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    hop = int(cfg["hop_sec"] * 16000)
    sc = TorchScorer(model, int(cfg["window_sec"] * 16000), hop, dev)
    items = []
    for p in paths:
        x = load_audio(p)
        items.append((x, 0, len(x)))
    stream, targets = build_sessions(items, None, "clean", hop, 16000, 4.0, seed=11)
    s = sc.score(stream)
    score = [float(s[a:b + 1].max()) if b >= a and a < len(s) else 0.0 for a, b in targets]
    rows, bad = [], []
    for i, p in enumerate(paths):
        d = res[i]
        h = has_akylai(d["text"])
        no_stt = not d["merged"] and not h
        reasons = []
        if no_stt and score[i] < 0.5:
            reasons.append("stt_no_akylai+model_low")
        row = {"path": f"{p.parent.name}/{p.name}", "voice": p.parent.name, "voice_id": voice_id.get(p.parent.name, ""),
               "text": text.get((p.parent.name, p.name), ""), "stt_text": d["text"], "merged": d["merged"], "has_akylai": h,
               "model_score": f"{score[i]:.4f}", "reasons": "+".join(reasons)}
        rows.append(row)
        if reasons:
            bad.append(row)
    outs = ((ROOT / "data" / "meta" / "synth_stt.csv", rows),                       # все транскрипты: рабочие данные
            (ROOT / "configs" / "exclusions" / "synth_both_exclude.csv", bad))     # брак: читает prepare_data.py
    for path, data in outs:
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(data)
    import collections as C
    cell = C.Counter(("STT есть" if r["has_akylai"] else ("склеено" if r["merged"] else "STT нет"), "модель ≥0.5" if float(r["model_score"]) >= 0.5 else "модель <0.5") for r in rows)
    print(f"\nминуты STT: было {before['used']}, стало {after['used']} (остаток {after['limit'] - after['used']})")
    for a_ in ("STT есть", "STT нет", "склеено"):
        print(f"  {a_:9s} модель ≥0.5: {cell[(a_, 'модель ≥0.5')]:4d}   модель <0.5: {cell[(a_, 'модель <0.5')]:4d}")
    print(f"брак (оба детектора «нет»): {len(bad)} из {len(rows)}; по голосам: {C.Counter(r['voice'] for r in bad).most_common(8)}")
    print("файлы: data/meta/synth_stt.csv (все), configs/exclusions/synth_both_exclude.csv (брак).")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "clones", "v2neg", "synth"])
    ap.add_argument("--model", default="runs/A_v3/best.pt", help="модель для второго детектора (режим synth)")
    ap.add_argument("--per-batch", type=int, default=120)
    ap.add_argument("--gap", type=float, default=1.5)
    ap.add_argument("--reserve", type=int, default=250, help="сколько минут STT обязательно оставить")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    key = g.load_key()
    if a.mode == "validate":
        validate(key)
    elif a.mode == "clones":
        clones(key, a.per_batch, a.gap, a.dry_run)
    elif a.mode == "v2neg":
        v2neg(key, a.per_batch, a.gap, a.dry_run, a.reserve)
    elif a.mode == "synth":
        synth(key, a.per_batch, a.gap, a.dry_run, a.model)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except g.Fatal as e:
        sys.exit(f"ОШИБКА: {e}")

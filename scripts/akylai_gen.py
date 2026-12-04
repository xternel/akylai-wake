"""Генерация синтетики через API akylai.com (docs/akylai_api.md): одна фраза x20 в одном запросе, нарезка по паузам.

Запрос = фраза, повторённая 20 раз через точку («Акылай. Акылай. ...»). Движок может повторить её больше или
меньше, поэтому число кусков НЕ проверяется: режем по паузам и оставляем куски с длиной речи в пределах ±30% медианы.
На голос: 4 запроса позитивов («Акылай.», «Акылай!», «Акылай?», «Эй, Акылай.») и 9 слов из WORDS по кругу
(голос с номером i берёт слова 9*i … 9*i+8 по модулю длины списка). Ставим emir и sezim первыми.

    data/raw/synth/positive/<голос>/akylai_<n>.wav
    data/raw/synth/confusable/<голос>/<слово>_<n>.wav
Готовые запросы пропускаются (data/raw/synth/requests_done.jsonl), нужно держать запас минут (--reserve).
Ключ берётся только из .env (AKYLAI_API_KEY): не печатается и никуда не пишется.
Минуты TTS считаются целыми на запрос (округление вверх), поэтому длинный запрос x20 стоит одну минуту.

    python scripts/akylai_gen.py --estimate                 # голоса и расчёт, TTS не вызывается
    python scripts/akylai_gen.py --test                     # 1 голос, 2 запроса -> data/listen_synth/ (в data/raw/synth не пишет)
    python scripts/akylai_gen.py                            # полный прогон (после «ок»)
"""
import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://akylai.com/api/v1"
USER_AGENT = "akylai-wake-gen/1.0"  # без него Cloudflare отвечает 403 (error 1010) на стандартный urllib
REPEATS = 20
POSITIVE_UNITS = ["Акылай.", "Акылай!", "Акылай?", "Эй, Акылай."]
WORDS = ["Ака", "Атай", "Алай", "Акай", "Аглая", "Кулай", "Кандай", "Андай", "Мындай", "Ушундай", "Ылай", "Ылайык",
         "Кылайын", "Кылалы", "Акыл", "Акылга", "Акылман", "Акылбек", "Акмарал", "Айжан", "Айгүл", "Айпери", "Айзада",
         "Лайк", "Давай", "Покупай", "Налей", "Окей", "Алло", "Алиса", "Маруся"]
WORDS_PER_VOICE = 9
FIRST_VOICES = ["emir", "sezim"]
REQUESTS_PER_VOICE = len(POSITIVE_UNITS) + WORDS_PER_VOICE

# нарезка (параметры проверены на «Кулай.» x20 голосом adilet: 39 слов, разброс длин 9,5%)
FR_MS = 5  # шаг огибающей
GAP_MS = 30  # тишина не короче этого режет куски
MIN_PIECE_MS = 150
PAD_MS = 40
TOL = 0.30  # куски вне ±30% медианы выбрасываем
MIN_KEPT = 8  # меньше годных кусков в запросе: запрос считаем неудачным
MIN_KEPT_SHARE = 0.6  # и если годных меньше 60% всех кусков (две группы длин: слово разрезано)


class Fatal(Exception):
    """Остановить весь прогон: плохой ключ, нет доступа, кончились минуты."""


def load_key():
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*(?:export\s+)?AKYLAI_API_KEY\s*=\s*(.*?)\s*$", line)
            if m:
                return m.group(1).strip("\"'")
    sys.exit("AKYLAI_API_KEY не найден в .env")


def api(base, key, method, path, body=None, idem=None, timeout=60):
    """(статус, json, заголовки). Сетевые ошибки поднимаются наверх."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method)
    req.add_header("Authorization", f"Bearer {key}")
    req.add_header("User-Agent", USER_AGENT)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if idem:
        req.add_header("Idempotency-Key", idem)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw, status, headers = r.read(), r.status, r.headers
    except urllib.error.HTTPError as e:
        raw, status, headers = e.read(), e.code, e.headers
    try:
        return status, json.loads(raw or b"{}"), headers
    except ValueError:
        return status, {}, headers


def download(base, key, url, dest):
    # ключ только на тот же хост, что и API: ссылка пришла из ответа сервера
    if urllib.parse.urlparse(url).netloc != urllib.parse.urlparse(base).netloc:
        raise Fatal("ссылка на аудио ведёт на другой хост, не отправляю туда ключ")
    req = urllib.request.Request(url)
    req.add_header("Authorization", f"Bearer {key}")
    req.add_header("User-Agent", USER_AGENT)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    tmp.replace(dest)


def usage(base, key):
    status, me, _ = api(base, key, "GET", "/me")
    if status != 200:
        raise Fatal(f"/me ответил {status}: {me.get('error', {}).get('code')}")
    return me["plan"]["name"], me["usage"]["audioMinutes"]


def slug(name):
    return re.sub(r"[^\w]+", "-", name.lower()).strip("-")


def tts_request(base, key, voice_id, text, dest, retries):
    """POST /tts, ждём задание, скачиваем в dest. Возвращает job или None. Один ключ идемпотентности на повторы."""
    idem = str(uuid.uuid4())  # повтор при сетевом сбое не создаст второе задание и не спишет минуты дважды
    last = ""
    for attempt in range(1, retries + 1):
        try:
            status, j, headers = api(base, key, "POST", "/tts", {"text": text, "voiceId": voice_id}, idem)
            if status == 429:
                time.sleep(int(headers.get("Retry-After", "5")))
                last = "rate_limited"
                continue
            if status in (401, 402, 403):
                raise Fatal(f"{status} {j.get('error', {}).get('code')}")
            if status >= 500:
                last = f"{status} {j.get('error', {}).get('code')}"
                time.sleep(5 * attempt)
                continue
            if status not in (200, 202):
                print(f"    запрос отклонён: {status} {j.get('error', {}).get('code')}")
                return None
            for _ in range(180):
                if j.get("status") in ("succeeded", "failed"):
                    break
                time.sleep(1)
                _, j, _ = api(base, key, "GET", f"/jobs/{j['id']}")
            if j.get("status") != "succeeded":
                code = (j.get("error") or {}).get("code")
                last = f"job {code}"
                idem = str(uuid.uuid4())  # провалившееся задание под тем же ключом вернётся снова
                if code in {"generation_failed", "stalled", "durable_runner_unavailable", None}:
                    continue
                return None
            dest.parent.mkdir(parents=True, exist_ok=True)
            download(base, key, j["result"]["audioUrl"], dest)
            if sf.info(dest).frames == 0:
                dest.unlink()
                last = "пустой wav"
                continue
            return j
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = f"сеть: {type(e).__name__}"
            time.sleep(5 * attempt)
    print(f"    не удалось за {retries} попытки: {last}")
    return None


# ---------- нарезка ----------
def speech_runs(x, sr):
    n = int(sr * FR_MS / 1000)
    m = len(x) // n
    db = 20 * np.log10(np.maximum(np.sqrt(np.mean(x[: m * n].reshape(m, n).astype(np.float64) ** 2, axis=1)), 1e-7))
    act = db > min(-45.0, db.max() - 25.0)
    d = np.diff(np.concatenate([[0], act.astype(int), [0]]))
    merged = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if merged and (a - merged[-1][1]) * FR_MS < GAP_MS:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if (b - a) * FR_MS >= MIN_PIECE_MS], n


def group_by_gaps(runs):
    """Для фраз из двух слов («Эй, Акылай.»): склеиваем куски через короткие паузы (запятая), если паузы бимодальны.
    Возвращает (куски, описание). Если двух групп нет, куски остаются отдельными словами."""
    gaps = np.array([(runs[i + 1][0] - runs[i][1]) * FR_MS for i in range(len(runs) - 1)], float)
    if len(gaps) < 6:
        return runs, "мало пауз"
    c1, c2 = np.percentile(gaps, 25), np.percentile(gaps, 75)
    for _ in range(25):
        short = gaps[np.abs(gaps - c1) <= np.abs(gaps - c2)]
        long_ = gaps[np.abs(gaps - c1) > np.abs(gaps - c2)]
        if len(short) == 0 or len(long_) == 0:
            return runs, "паузы одного вида"
        c1, c2 = short.mean(), long_.mean()
    info = f"паузы: короткие ~{c1:.0f} мс ({len(short)}), длинные ~{c2:.0f} мс ({len(long_)})"
    if c2 / max(c1, 1.0) < 1.5:
        return runs, info + " -> не бимодальны, слова остаются отдельно"
    t = (c1 + c2) / 2
    out = [list(runs[0])]
    for i in range(1, len(runs)):
        if gaps[i - 1] < t:
            out[-1][1] = runs[i][1]
        else:
            out.append(list(runs[i]))
    return [(a, b) for a, b in out], info + f" -> склеено по порогу {t:.0f} мс"


def cut_request(path, words_in_unit):
    """Куски запроса. Возвращает dict: pieces [(начало, конец, речь_мс)] годные, total (все), info, ok."""
    x, sr = sf.read(path, dtype="float32")
    runs, n = speech_runs(x, sr)
    info = ""
    if words_in_unit > 1 and len(runs) > 1:
        runs, info = group_by_gaps(runs)
    if not runs:
        return dict(x=x, sr=sr, pieces=[], total=0, info="речи нет", ok=False, median=0)
    durs = np.array([(b - a) * FR_MS for a, b in runs], float)
    med = float(np.median(durs))
    pad = int(PAD_MS / FR_MS)
    pieces = []
    for i, (a, b) in enumerate(runs):
        if not (1 - TOL) * med <= durs[i] <= (1 + TOL) * med:
            continue
        left = (a - runs[i - 1][1]) // 2 if i else a
        right = (runs[i + 1][0] - b) // 2 if i + 1 < len(runs) else len(x) // n - b
        pieces.append(((a - min(pad, left)) * n, (b + min(pad, right)) * n, int(durs[i])))
    ok = len(pieces) >= MIN_KEPT and len(pieces) >= MIN_KEPT_SHARE * len(runs)
    return dict(x=x, sr=sr, pieces=pieces, total=len(runs), info=info, ok=ok, median=med)


def unit_text(unit):
    return " ".join([unit] * REPEATS)


def voice_words(idx):
    return [WORDS[(WORDS_PER_VOICE * idx + j) % len(WORDS)] for j in range(WORDS_PER_VOICE)]


def ordered_voices(all_voices):
    """Имена папок: имя голоса, у повторов (у семи имён в API по два голоса) к имени добавляется хвост id.
    Порядок: emir, sezim, затем по алфавиту. idx стабилен: от него зависят слова, поэтому --skip-voices его не сдвигает."""
    used, vs = set(), []
    for v in sorted(all_voices, key=lambda v: (v["name"].lower(), v["id"])):
        d = slug(v["name"]) or v["id"][-8:]
        if d in used:
            d = f"{d}-{v['id'][-6:]}"
        used.add(d)
        vs.append(dict(v, dir=d))
    first = [x for k in FIRST_VOICES for x in vs if x["dir"] == k]
    out = first + sorted((x for x in vs if x["dir"] not in FIRST_VOICES), key=lambda x: x["dir"])
    for i, x in enumerate(out):
        x["idx"] = i
    return out


def load_done(out):
    p = out / "requests_done.jsonl"
    if not p.exists():
        return set()
    return {(d["voice"], d["unit"]) for d in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if d}


def save_pieces(res, folder, name_for, first_n):
    folder.mkdir(parents=True, exist_ok=True)
    for k, (s, e, _) in enumerate(res["pieces"]):
        sf.write(folder / name_for(first_n + k), res["x"][s:e], res["sr"], subtype="PCM_16")


def next_index(folder, prefix):
    nums = [int(m.group(1)) for p in folder.glob(f"{prefix}_*.wav") if (m := re.fullmatch(rf"{re.escape(prefix)}_(\d+)\.wav", p.name))]
    return max(nums, default=0) + 1


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--test", action="store_true", help="1 голос, 2 запроса, результат только в data/listen_synth/")
    ap.add_argument("--skip-voices", nargs="*", default=[], help="имена голосов, которые уже использовали коллеги")
    ap.add_argument("--max-voices", type=int, default=None)
    ap.add_argument("--reserve", type=int, default=40, help="сколько минут TTS оставить нетронутыми")
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "synth"))
    ap.add_argument("--pause", type=float, default=2.5)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--retry-flagged", action="store_true", help="повторить запросы, отмеченные как неудачные")
    ap.add_argument("--base", default=BASE)
    a = ap.parse_args()
    key, base, out = load_key(), a.base, Path(a.out)

    plan, u0 = usage(base, key)
    left0 = u0["limit"] - u0["used"]
    status, v, _ = api(base, key, "GET", "/voices?language=ky")
    if status != 200:
        raise Fatal(f"/voices ответил {status}")
    voices = ordered_voices([x for x in v["voices"] if x.get("available") and x.get("type") == "system"])
    skip = {s.lower() for s in a.skip_voices}
    voices = [x for x in voices if x["dir"] not in skip and x["name"].lower() not in skip]
    if a.max_voices:
        voices = voices[: a.max_voices]
    fit = max(0, (left0 - a.reserve) // REQUESTS_PER_VOICE)
    print(f"тариф {plan}; минуты TTS: использовано {u0['used']} из {u0['limit']}, остаток {left0}, запас {a.reserve}")
    print(f"голосов доступно {len(voices)} (первые: {[x['dir'] for x in voices[:4]]}); запросов на голос {REQUESTS_PER_VOICE} "
          f"(по 1 минуте) -> при запасе {a.reserve} влезает голосов: {fit}")

    if a.estimate:
        return
    if a.test:
        return run_test(base, key, voices[0], a, u0)

    done = load_done(out)
    manifest = out / "manifest_pieces.csv"
    out.mkdir(parents=True, exist_ok=True)
    new_manifest = not manifest.exists()
    left = left0
    n_saved = n_flagged = n_voices = 0
    with open(manifest, "a", encoding="utf-8", newline="") as mf, open(out / "requests_done.jsonl", "a", encoding="utf-8") as sf_state:
        w = csv.writer(mf)
        if new_manifest:
            w.writerow(["role", "voice", "voice_id", "file", "text", "job_id", "speech_ms"])
        try:
            for voice in voices:
                jobs = [("positive", u) for u in POSITIVE_UNITS] + [("confusable", f"{wd}.") for wd in voice_words(voice["idx"])]
                todo = [(k, u) for k, u in jobs if (voice["dir"], u) not in done]
                if not todo:
                    continue
                if left - len(todo) < a.reserve:
                    print(f"СТОП: остаток {left} минут, голосу {voice['dir']} нужно {len(todo)}, запас {a.reserve} не сохраняется")
                    break
                print(f"\n== голос {voice['dir']} ({voice.get('gender')}), запросов {len(todo)} ==", flush=True)
                for kind, unit in todo:
                    tmp = out / "_tmp" / f"{voice['dir']}_{slug(unit)}.wav"
                    job = tts_request(base, key, voice["id"], unit_text(unit), tmp, a.retries)
                    if not job:
                        print(f"    «{unit}»: запрос не удался")
                        continue
                    left -= max(1, -(-job["result"].get("durationMs", 0) // 60000))
                    res = cut_request(tmp, len(unit.rstrip('.!?').split()))
                    folder = out / kind / voice["dir"]
                    word = unit.rstrip(".!?")
                    prefix = "akylai" if kind == "positive" else word
                    n0 = next_index(folder, prefix) if res["ok"] else 0
                    if res["ok"]:
                        save_pieces(res, folder, lambda n, p=prefix: f"{p}_{n}.wav", n0)
                        for k, (s_, e_, ms) in enumerate(res["pieces"]):
                            w.writerow([kind, voice["dir"], voice["id"], f"{prefix}_{n0 + k}.wav", unit, job["id"], ms])
                        n_saved += len(res["pieces"])
                    else:
                        n_flagged += 1
                    sf_state.write(json.dumps({"voice": voice["dir"], "kind": kind, "unit": unit, "job": job["id"],
                                               "runs": res["total"], "kept": len(res["pieces"]), "saved": res["ok"],
                                               "median_ms": res["median"], "info": res["info"]}, ensure_ascii=False) + "\n")
                    mf.flush()
                    sf_state.flush()
                    tmp.unlink(missing_ok=True)
                    print(f"    «{unit}»: кусков {res['total']}, годных {len(res['pieces'])}, медиана {res['median']:.0f} мс"
                          f"{'' if res['ok'] else '  НЕ СОХРАНЕНО (мало годных или две группы длин)'}", flush=True)
                    time.sleep(a.pause)
                n_voices += 1
                _, u = usage(base, key)  # сверяем остаток по факту раз в голос
                left = u["limit"] - u["used"]
        except Fatal as e:
            print(f"\nОСТАНОВЛЕНО: {e}")
    _, u1 = usage(base, key)
    print(f"\nголосов обработано {n_voices}; сохранено кусков {n_saved}; неудачных запросов {n_flagged}; "
          f"минуты TTS: было {u0['used']}, стало {u1['used']} (остаток {u1['limit'] - u1['used']})")


def run_test(base, key, voice, a, u0):
    """Два запроса: «Эй, Акылай.» (самая трудная фраза) и первое слово голоса; результат только в data/listen_synth/."""
    out = ROOT / "data" / "listen_synth"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("gen_*.wav"):
        old.unlink()
    cases = [("positive", "Эй, Акылай."), ("confusable", f"{voice_words(voice['idx'])[0]}.")]
    print(f"\nтест: голос {voice['dir']} ({voice.get('gender')}), запросы: {[u for _, u in cases]}\n")
    for kind, unit in cases:
        full = out / f"gen_{voice['dir']}_{kind}_{slug(unit)}_FULL.wav"
        job = tts_request(base, key, voice["id"], unit_text(unit), full, a.retries)
        if not job:
            print(f"«{unit}»: запрос не удался")
            continue
        words = len(unit.rstrip(".!?").split())
        res = cut_request(full, words)
        n_req = REPEATS
        print(f"«{unit}» x{n_req}: аудио {job['result'].get('durationMs', 0) / 1000:.1f} с; кусков по паузам {res['total']} "
              f"(просили {n_req}, множитель {res['total'] / n_req:.2f}); годных ±30% {len(res['pieces'])}; медиана {res['median']:.0f} мс; "
              f"{'ГОДНЫЙ запрос' if res['ok'] else 'НЕГОДНЫЙ'}")
        if res["info"]:
            print(f"   {res['info']}")
        if res["pieces"]:
            durs = [p[2] for p in res["pieces"]]
            print(f"   длины годных кусков, мс: мин {min(durs)}, макс {max(durs)}")
            for k, i in enumerate(np.linspace(0, len(res["pieces"]) - 1, min(5, len(res["pieces"]))).round().astype(int)):
                s, e, ms = res["pieces"][i]
                sf.write(out / f"gen_{voice['dir']}_{kind}_{slug(unit)}_{k + 1}of5_{ms}ms.wav", res["x"][s:e], res["sr"], subtype="PCM_16")
        time.sleep(a.pause)
    _, u1 = usage(base, key)
    spent = u1["used"] - u0["used"]
    left = u1["limit"] - u1["used"]
    per = max(spent, 1) / len(cases)
    fit = int((left - a.reserve) // (REQUESTS_PER_VOICE * per))
    print(f"\nминуты TTS: потрачено на тест {spent}, остаток {left}; цена запроса {per:.2f} мин")
    print(f"при запасе {a.reserve} мин и {REQUESTS_PER_VOICE} запросах на голос влезает голосов: {fit}")
    print(f"файлы для прослушивания: {out} (префикс gen_)")


if __name__ == "__main__":
    try:
        main()
    except Fatal as e:
        sys.exit(f"ОШИБКА: {e}")

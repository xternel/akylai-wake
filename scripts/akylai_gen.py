"""Позитивы «Акылай» встроенными ky-голосами akylai.com (docs/akylai_api.md): ОДИН клип на запрос, без нарезки.

На голос 4 запроса: «Акылай.», «Акылай!», «Акылай?», «Эй, Акылай.». Порядок голосов: emir, sezim (их в config
отправляют целиком в test), дальше по алфавиту. Каждый запрос стоит минуту TTS (округление вверх), поэтому
67 голосов x 4 = 268 минут; держим запас (--reserve).

    data/raw/synth/positive/<голос>/akylai_<n>.wav
Готовые запросы пропускаются (data/raw/synth/requests_done_single.jsonl). Ключ берётся только из .env
(AKYLAI_API_KEY): не печатается и никуда не пишется.

    python scripts/akylai_gen.py --estimate     # голоса и расчёт, TTS не вызывается
    python scripts/akylai_gen.py --test         # 2 голоса, 8 запросов -> data/listen_synth/gen2_* (в data/raw/synth не пишет)
    python scripts/akylai_gen.py                # полный прогон (после «ок»; клипы из --test переиспользуются)
"""
import argparse
import json
import re
import shutil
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
UNITS = ["Акылай.", "Акылай!", "Акылай?", "Эй, Акылай."]
FIRST_VOICES = ["emir", "sezim"]
MIN_MS, MAX_MS, MIN_RMS_DB = 250, 4000, -50.0  # быстрая проверка клипа: не обрывок, не слишком длинный, не тишина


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
            for _ in range(120):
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


def clip_stats(path):
    x, sr = sf.read(path, dtype="float32")
    rms = 20 * np.log10(max(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 1e-10))
    return 1000 * len(x) / sr, rms


def clip_ok(ms, rms):
    return bool(MIN_MS <= ms <= MAX_MS and rms >= MIN_RMS_DB)  # bool(): numpy.bool_ не сериализуется в JSON


def ordered_voices(all_voices):
    """Имена папок: имя голоса, у повторов (у семи имён в API по два голоса) к имени добавляется хвост id.
    Порядок: emir, sezim, затем по алфавиту."""
    used, vs = set(), []
    for v in sorted(all_voices, key=lambda v: (v["name"].lower(), v["id"])):
        d = slug(v["name"]) or v["id"][-8:]
        if d in used:
            d = f"{d}-{v['id'][-6:]}"
        used.add(d)
        vs.append(dict(v, dir=d))
    first = [x for k in FIRST_VOICES for x in vs if x["dir"] == k]
    return first + sorted((x for x in vs if x["dir"] not in FIRST_VOICES), key=lambda x: x["dir"])


def load_state(path):
    if not path.exists():
        return {}
    return {(d["voice"], d["unit"]): d for d in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if d}


def next_index(folder):
    nums = [int(m.group(1)) for p in folder.glob("akylai_*.wav") if (m := re.fullmatch(r"akylai_(\d+)\.wav", p.name))]
    return max(nums, default=0) + 1


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--test", action="store_true", help="первые 2 голоса, результат только в data/listen_synth/")
    ap.add_argument("--skip-voices", nargs="*", default=[], help="имена голосов, которые уже использовали коллеги")
    ap.add_argument("--max-voices", type=int, default=None)
    ap.add_argument("--reserve", type=int, default=40, help="сколько минут TTS оставить нетронутыми")
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "synth"))
    ap.add_argument("--pause", type=float, default=2.5)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--base", default=BASE)
    a = ap.parse_args()
    key, base, out = load_key(), a.base, Path(a.out)
    listen = ROOT / "data" / "listen_synth"

    plan, u0 = usage(base, key)
    left = u0["limit"] - u0["used"]
    status, v, _ = api(base, key, "GET", "/voices?language=ky")
    if status != 200:
        raise Fatal(f"/voices ответил {status}")
    voices = ordered_voices([x for x in v["voices"] if x.get("available") and x.get("type") == "system"])
    skip = {s.lower() for s in a.skip_voices}
    voices = [x for x in voices if x["dir"] not in skip and x["name"].lower() not in skip]
    if a.max_voices:
        voices = voices[: a.max_voices]
    need = len(voices) * len(UNITS)
    print(f"тариф {plan}; минуты TTS: использовано {u0['used']} из {u0['limit']}, остаток {left}, запас {a.reserve}")
    print(f"голосов {len(voices)} (первые: {[x['dir'] for x in voices[:4]]}) x {len(UNITS)} запроса = {need} минут; "
          f"после прогона останется {left - need} (запас {a.reserve}: {'хватает' if left - need >= a.reserve else 'НЕ ХВАТАЕТ'})")
    if a.estimate:
        return

    test_state_path = listen / "gen2_state.jsonl"
    if a.test:
        listen.mkdir(parents=True, exist_ok=True)
        test_state = load_state(test_state_path)
        todo = [(x, u) for x in voices[:2] for u in UNITS if (x["dir"], u) not in test_state]
        with open(test_state_path, "a", encoding="utf-8") as sf_state:
            for i, (voice, unit) in enumerate(todo, 1):
                dest = listen / f"gen2_{voice['dir']}_{UNITS.index(unit) + 1}_{slug(unit)}.wav"
                print(f"[{i}/{len(todo)}] {voice['dir']} «{unit}»", flush=True)
                job = tts_request(base, key, voice["id"], unit, dest, a.retries)
                if not job:
                    continue
                ms, rms = clip_stats(dest)
                sf_state.write(json.dumps({"voice": voice["dir"], "unit": unit, "file": dest.name, "job": job["id"],
                                           "ms": round(ms), "rms_db": round(rms, 1)}, ensure_ascii=False) + "\n")
                sf_state.flush()
                print(f"    {ms:.0f} мс, {rms:.1f} дБ {'ок' if clip_ok(ms, rms) else 'ПОДОЗРИТЕЛЬНЫЙ'}")
                time.sleep(a.pause)
        _, u1 = usage(base, key)
        print(f"\nминуты TTS: было {u0['used']}, стало {u1['used']} (потрачено {u1['used'] - u0['used']}); файлы: {listen} (gen2_*)")
        rest = (len(voices) - 2) * len(UNITS)
        print(f"полный прогон: ещё {rest} запросов на {len(voices) - 2} голосов ≈ {rest} мин; остаток после: {u1['limit'] - u1['used'] - rest}")
        return

    test_state = load_state(test_state_path)  # клипы теста переиспользуем, чтобы не платить дважды
    state_path = out / "requests_done_single.jsonl"
    done = load_state(state_path)
    out.mkdir(parents=True, exist_ok=True)
    n_new = n_reused = n_flagged = 0
    with open(state_path, "a", encoding="utf-8") as st:
        try:
            for voice in voices:
                folder = out / "positive" / voice["dir"]
                for unit in UNITS:
                    if (voice["dir"], unit) in done:
                        continue
                    tr = test_state.get((voice["dir"], unit))
                    if tr and (listen / tr["file"]).exists():  # из теста: просто копируем
                        n = next_index(folder)
                        folder.mkdir(parents=True, exist_ok=True)
                        shutil.copy(listen / tr["file"], folder / f"akylai_{n}.wav")
                        rec = {"voice": voice["dir"], "unit": unit, "file": f"akylai_{n}.wav", "job": tr["job"], "ms": tr["ms"],
                               "rms_db": tr["rms_db"], "saved": True, "from": "test"}
                        st.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        st.flush()
                        n_reused += 1
                        continue
                    if left - 1 < a.reserve:
                        raise Fatal(f"остаток {left} минут: запас {a.reserve} не сохраняется")
                    tmp = out / "_tmp" / f"{voice['dir']}_{slug(unit)}.wav"
                    print(f"{voice['dir']} «{unit}»", flush=True)
                    job = tts_request(base, key, voice["id"], unit, tmp, a.retries)
                    if not job:
                        continue
                    left -= 1
                    ms, rms = clip_stats(tmp)
                    ok = clip_ok(ms, rms)
                    n = next_index(folder)
                    if ok:
                        folder.mkdir(parents=True, exist_ok=True)
                        shutil.move(tmp, folder / f"akylai_{n}.wav")
                        n_new += 1
                    else:
                        n_flagged += 1
                        print(f"    не сохранён: {ms:.0f} мс, {rms:.1f} дБ")
                    tmp.unlink(missing_ok=True)
                    st.write(json.dumps({"voice": voice["dir"], "unit": unit, "file": f"akylai_{n}.wav" if ok else "", "job": job["id"],
                                         "ms": round(ms), "rms_db": round(rms, 1), "saved": ok}, ensure_ascii=False) + "\n")
                    st.flush()
                    time.sleep(a.pause)
        except Fatal as e:
            print(f"\nОСТАНОВЛЕНО: {e}")
    _, u1 = usage(base, key)
    print(f"\nновых клипов {n_new}, из теста {n_reused}, не сохранено {n_flagged}; "
          f"минуты TTS: было {u0['used']}, стало {u1['used']} (остаток {u1['limit'] - u1['used']})")


if __name__ == "__main__":
    try:
        main()
    except Fatal as e:
        sys.exit(f"ОШИБКА: {e}")

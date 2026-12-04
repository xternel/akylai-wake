"""Нарезка длинных аудио akylai.com (data/raw/akylai_tts/) по паузам.

confusable/<голос>.wav : 27 слов, весь список 3 раза подряд -> 81 кусок, имена <слово><n>.wav (n = 1..3)
positive/<голос>.wav   : 30 фраз с «Акылай»                  -> 30 кусков, имена akylai<n>.wav (n = 1..30)

Файл сохраняется ТОЛЬКО если число кусков совпало с ожидаемым: иначе подписи по порядку
были бы неверными. Для несовпавших файлов печатается, где именно не сошлось
(слишком длинные куски = склеенные слова), рисуется картинка и пишется таблица кусков.

Запуск:
    python scripts/split_tts.py [папка_с_аудио] [куда_сохранять] [куда_отчёт]
По умолчанию: data/raw/akylai_tts  data/raw/synth  reports/split_tts
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]

WORDS = ["Аглая", "Кулай", "Кандай", "Андай", "Мындай", "Ушундай", "Ылай", "Ылайык", "Кылайын",
         "Кылалы", "Акыл", "Акылга", "Акылман", "Акылбек", "Акмарал", "Айжан", "Айгүл", "Айпери",
         "Айзада", "Лайк", "Давай", "Покупай", "Налей", "Окей", "Алло", "Алиса", "Маруся"]
REPEATS = 3
N_POSITIVE = 30

FRAME_MS = 5
REL_DB = 40  # тишина = тише пика файла больше чем на столько дБ
MIN_PAUSE_MS = 150  # паузы короче этого куски не разделяют
MIN_PIECE_MS = 80  # кусок короче этого считаем щелчком
PAD_MS = 50  # запас по краям куска, не больше половины соседней паузы
LONG, SHORT = 1.5, 0.4  # во сколько раз кусок длиннее/короче медианы, чтобы его пометить


def expected(role):
    """Имена файлов в порядке следования кусков в записи."""
    if role == "confusable":
        return [f"{w}{n}.wav" for n in range(1, REPEATS + 1) for w in WORDS]
    return [f"akylai{n}.wav" for n in range(1, N_POSITIVE + 1)]


def envelope_db(x, sr):
    n = int(sr * FRAME_MS / 1000)
    m = len(x) // n
    rms = np.sqrt(np.mean(x[: m * n].reshape(m, n).astype(np.float64) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-7)), n


def split_pieces(x, sr):
    """[(начало, конец)] в сэмплах: серии громких кадров, склеенные, если пауза между ними короче MIN_PAUSE_MS."""
    db, n = envelope_db(x, sr)
    act = db >= db.max() - REL_DB
    d = np.diff(np.concatenate([[0], act.astype(int), [0]]))
    runs = list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
    merged = []
    for a, b in runs:
        if merged and (a - merged[-1][1]) * FRAME_MS < MIN_PAUSE_MS:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    merged = [(a, b) for a, b in merged if (b - a) * FRAME_MS >= MIN_PIECE_MS]
    pad = int(sr * PAD_MS / 1000)
    out = []
    for i, (a, b) in enumerate(merged):
        s, e = a * n, b * n
        left = (s - merged[i - 1][1] * n) // 2 if i else s
        right = (merged[i + 1][0] * n - e) // 2 if i + 1 < len(merged) else len(x) - e
        out.append((s - min(pad, left), e + min(pad, right)))
    return out, db


def voice_name(p):
    return p.stem.replace("akylai.com_tts_", "")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "akylai_tts"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "raw" / "synth"
    rep = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "reports" / "split_tts"
    rep.mkdir(parents=True, exist_ok=True)

    rows, summary = [], []
    for role in ("confusable", "positive"):
        names = expected(role)
        files = sorted((src / role).glob("*.wav"))
        fig, axes = plt.subplots(len(files), 1, figsize=(18, 2.2 * len(files)), squeeze=False)
        for ax, p in zip(axes[:, 0], files):
            x, sr = sf.read(p, dtype="float32")
            pieces, db = split_pieces(x, sr)
            voice = voice_name(p)
            ok = len(pieces) == len(names)
            durs = np.array([(e - s) / sr for s, e in pieces])
            med = float(np.median(durs)) if len(durs) else 0.0
            for i, (s, e) in enumerate(pieces):
                flag = "long" if durs[i] > LONG * med else "short" if durs[i] < SHORT * med else ""
                rows.append([role, voice, i + 1, f"{s / sr:.2f}", f"{e / sr:.2f}", f"{1000 * durs[i]:.0f}", flag])
            if ok:
                d = out / role / voice
                d.mkdir(parents=True, exist_ok=True)
                for (s, e), name in zip(pieces, names):
                    sf.write(d / name, x[s:e], sr, subtype="PCM_16")
            t = np.arange(len(db)) * FRAME_MS / 1000
            ax.plot(t, db, lw=0.5)
            ax.set_ylim(db.max() - 70, db.max() + 2)
            ax.set_ylabel(voice, rotation=0, ha="right")
            for s, _ in pieces:
                ax.axvline(s / sr, color="r", lw=0.4)
            ax.set_title(f"{role}/{voice}: найдено {len(pieces)}, ожидается {len(names)}", fontsize=8, loc="left", pad=1)
            longs = [(f"{s / sr:.1f}-{e / sr:.1f}с", round(1000 * dd)) for (s, e), dd in zip(pieces, durs)
                     if dd > LONG * med][:4]
            summary.append((role, voice, sr, len(pieces), len(names), ok, med, longs))
        fig.tight_layout()
        fig.savefig(rep / f"{role}.png", dpi=80)
        plt.close(fig)

    with open(rep / "pieces.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["role", "voice", "idx", "start_s", "end_s", "dur_ms", "flag"])
        w.writerows(rows)

    print(f"{'роль':11s} {'голос':9s} {'sr':>6s} {'найдено':>8s} {'нужно':>6s}  статус     медиана кус., мс | самые длинные куски (возможно склеены)")
    for role, voice, sr, found, need, ok, med, longs in summary:
        print(f"{role:11s} {voice:9s} {sr:6d} {found:8d} {need:6d}  {'СОХРАНЁН' if ok else 'не совпало':10s} {1000 * med:8.0f}         | {longs if not ok else ''}")
    n_ok = sum(s[5] for s in summary)
    print(f"\nсохранено файлов: {n_ok} из {len(summary)}  -> {out}")
    print(f"картинки и таблица кусков: {rep}")


if __name__ == "__main__":
    main()

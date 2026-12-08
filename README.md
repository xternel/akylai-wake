# akylai-wake

Детектор слова-активации «Акылай» (кыргызский) для голосового ассистента KAIRI. Модель слушает поток 16 кГц
и срабатывает только на «Акылай», устойчиво к шуму, обычной речи и похожим словам (Алтынай, Кулай, Асылай…).

- **Целевое устройство:** NXP i.MX 8M Plus. Модель экспортируется в ONNX (сырой звук → вероятность),
  на устройстве нужны только `numpy` и `onnxruntime`. Интеграция в колонку в рамках этой задачи не делалась.
- **Метрика:** recall (доля пойманных «Акылай») при фиксированном числе ложных срабатываний в час (FA/h), а не accuracy.
- **Отчёт:** [docs/report.md](docs/report.md) — данные, чистка, версии моделей, итоги и ограничения.

## Результат: модель A_v3

Финальная модель: `export/A_v3/akylai.onnx` (+ `akylai.json` с окном, шагом и порогом), чекпоинт `runs/A_v3/best.pt`.
Порог **0,938** выбран на val при 0,5 FA/h (`reports/A_v3_val/`); test в выборе порога не участвовал.

Test (`reports/A_v4/report.md`): 2 509 «Акылай», 6,5 ч звука без слова, 1 236 похожих слов.

| рабочая точка | recall (среднее по тишине и шуму 15/5/0 дБ) | в тишине | при SNR 0 дБ | срабатывает на похожих словах |
|---|---|---|---|---|
| ≤ 0,5 FA/h | 88,4% | 94,0% | 80,2% | 0,1% |
| ≤ 1 FA/h | 91,9% | 96,5% | 85,5% | 0,2% |

Recall в тишине по источникам (0,5 | 1 FA/h): основной датасет 99,2 | 99,5%; записи 16 кГц (данные Simonlob 2024)
67 | 83% и 61 | 75%; незнакомые клонированные голоса 82 | 88%. Подробности, оговорки и разбор ошибок — в `notes.md`
и `reports/`. Важно: качество на самом устройстве не измерялось, записей с i.MX 8M Plus в данных нет.

## Состав репозитория

| папка | что внутри |
|---|---|
| `akylai_wake/` | модель (log-mel + BC-ResNet), аугментации, пулы данных, потоковая оценка |
| `scripts/` | исследование данных, подготовка, обучение, оценка, экспорт; генерация и проверка синтетики через API akylai.com |
| `configs/default.yaml` | все источники данных, роли (positive / confusable / negative / speech / noise / rir), сплиты, параметры обучения |
| `runtime/` | `detector.py` (детектор для устройства) и `mic_demo.py` (проверка с микрофоном) |
| `tests/run_smoke.py` | проверка всего пайплайна на маленьком искусственном датасете (~5 минут) |
| `reports/` | отчёты оценки моделей A_v1 … A_v4 |
| `notes.md` | выводы по данным: что в датасетах, ошибки разметки, риски |

## Установка

Python 3.12, Windows (Git Bash или PowerShell):

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe tests/run_smoke.py        # должно закончиться строкой SMOKE TEST PASSED
```

## Данные (в репозиторий не входят, папка `data/`)

| что | куда положить |
|---|---|
| `KaniTTS-research-team/wake-word-metadata-akylai-dataset-v2` (Hugging Face) | `data/raw/hf/akylai_v2` (`hf download … --repo-type dataset --local-dir data/raw/hf/akylai_v2`) |
| `Simonlob/Wake_word_Akylai` (Hugging Face, нужен доступ) | `data/raw/hf/simonlob_2024` |
| RIRS_NOISES, MUSAN, ESC-50 | `scripts/download_data.py --rirs --musan --esc50` → `data/raw/` |
| Common Voice Kyrgyz (скачивается вручную) | `data/raw/common_voice_ky` (нужны `clips/` и `*.tsv`) |
| наборы от команды (`hard_negatives`, `tts_hard_negatives`, `akylai_negative`, `youtube_negatives`, `cloned`) | `data/raw/shared/*.parquet` |
| синтетика akylai.com | `data/raw/synth/positive/<голос>/` (генерирует `scripts/akylai_gen.py`), `data/raw/akylai_tts/` |

Списки исключённых клипов (брак, дубли, ошибки разметки) входят в репозиторий: `configs/exclusions/`,
их читает `prepare_data.py`. Как пересобрать:

| список | скрипт |
|---|---|
| `v2_bad.csv` | `explore.py` → `find_bad_clips.py` (плюс 7 ошибок разметки, проверенных на слух, прямо в скрипте) |
| `simonlob_exclude.csv` | `make_simonlob_exclude.py` (дубли akylai_v2, брак) |
| `cloned_exclude.csv` | `make_cloned_exclude.py` (тишина, обрывки) |
| `cloned_both_exclude.csv` | `akylai_stt_check.py clones` → `make_cloned_both_exclude.py` (STT и модель A_v2 оба не слышат «Акылай») |
| `synth_both_exclude.csv` | `akylai_stt_check.py synth` (то же правило для синтетики akylai.com) |

Проверки через распознавание речи (`akylai_stt_check.py`) требуют ключ akylai.com и тратят минуты STT.

## Пайплайн

```bash
.venv/Scripts/python.exe scripts/prepare_data.py                               # data/raw -> пулы в data/prepared
.venv/Scripts/python.exe scripts/train.py --run A_v3                           # ~1 час на RTX 4060
.venv/Scripts/python.exe scripts/evaluate.py --models runs/A_v3/best.pt --split val --out reports/A_v3_val
.venv/Scripts/python.exe scripts/evaluate.py --models runs/A_v3/best.pt --out reports/A_v3
.venv/Scripts/python.exe scripts/export_onnx.py --ckpt runs/A_v3/best.pt --out export/A_v3/akylai.onnx \
    --threshold-from reports/A_v3_val/results.json --fa-target 0.5
```

## Запуск детектора

```python
import sys; sys.path.insert(0, "runtime")
from detector import WakeWordDetector
det = WakeWordDetector("export/A_v3/akylai.onnx")   # порог и параметры берутся из akylai.json
fired = det.process(chunk)                          # chunk: 16 кГц моно, float32 или int16, лучше по 1280 сэмплов
```

Проверка с микрофоном ноутбука (нужен `sounddevice`, есть в `requirements.txt`):

```bash
.venv/Scripts/python.exe runtime/mic_demo.py --model export/A_v3/akylai.onnx --save-triggers data/raw/triggers
```

Сохранённые ложные срабатывания можно положить в `data/raw/real/false_alarms/` — это источник негативов в конфиге.

## Проверка микрофоном ноутбука

Модель `export/A_v3/akylai.onnx`, `runtime/mic_demo.py` с порогом по умолчанию 0,938 (из `akylai.json`), микрофон ноутбука, один диктор.

| что | результат |
|---|---|
| «Акылай» вблизи | 9 из 10 |
| «Акылай» с 2–3 метров | 9 из 10 |
| «Акылай» тихо | 5 из 5 |
| **итого «Акылай»** | **23 из 25 (92%)** |
| похожие слова по 3 раза: «Ака», «Алтынай», «Асылай» | 0 срабатываний |
| «Акула», 3 раза | 1 ложное срабатывание |
| 10 минут разговора и видео с речью | 0 ложных срабатываний |

Оговорка: один диктор, микрофон ноутбука, не устройство. 25 попыток и 10 минут фона — слишком мало для точных цифр: FA/h (ложные в час) за 10 минут не измерить.

## API akylai.com

Синтетические позитивы и проверка разметки делаются через API akylai.com: документация —
<https://akylai.com/docs/api>. Ключ кладётся в файл `.env` в корне (`AKYLAI_API_KEY=…`); `.env` в `.gitignore`
и в репозиторий не попадает. Тариф считается минутами на запрос (короткий клип = 1 минута).

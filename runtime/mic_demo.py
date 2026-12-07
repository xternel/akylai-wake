"""Live microphone test. Shows the score, beeps on detection, and (optionally) saves
every detection to a folder so false alarms can be collected and fed back into training.

    pip install sounddevice
    python runtime/mic_demo.py --model export/akylai.onnx --save-triggers data/raw/triggers

Put the saved clips that were NOT "Akylai" into data/raw/real/false_alarms/ (it is a
negative source in the config), re-run prepare_data.py and fine-tune.
"""
from __future__ import annotations

import argparse
import queue
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector import WakeWordDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--device", default=None, help="sounddevice input device index/name")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--save-triggers", default=None)
    args = ap.parse_args()
    import sounddevice as sd

    det = WakeWordDetector(args.model, threshold=args.threshold)
    q: queue.Queue = queue.Queue()
    hist = np.zeros(16000 * 3, np.float32)

    def cb(indata, frames, t, status):
        q.put(indata[:, args.channel].copy())

    print(f"listening… threshold={det.threshold:.3f}  (Ctrl+C to stop)")
    n_fire = 0
    with sd.InputStream(samplerate=16000, channels=args.channels, dtype="float32", blocksize=1280,
                        device=args.device, callback=cb):
        while True:
            x = q.get()
            hist = np.concatenate([hist[len(x):], x])
            fired = det.process(x)
            s = det.last_score
            bar = "#" * int(s * 40)
            print(f"\r{s:5.3f} |{bar:<40}|", end="", flush=True)
            if fired:
                n_fire += 1
                print(f"\n>>> AKYLAI detected (#{n_fire}, score {s:.3f})")
                sys.stdout.write("\a")
                if args.save_triggers:
                    import soundfile as sf
                    p = Path(args.save_triggers)
                    p.mkdir(parents=True, exist_ok=True)
                    sf.write(p / f"trigger_{time.strftime('%Y%m%d_%H%M%S')}_{s:.3f}.wav", hist, 16000)


if __name__ == "__main__":
    main()

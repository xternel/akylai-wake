# Akylai wake-word benchmark

Test material: **2113** wake-word utterances (each tested in clean, 15, 5, 0 dB background), **7.15 h** of audio without the wake word, **529** confusable utterances.  
Detection: fire after 2 consecutive 80 ms frames above threshold, 2.0 s refractory.

![DET](det.png)

## A_v3/best.pt (step 20000)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9902 | 0.00 | 94.1% | 98.8% | 98.3% | 95.3% | 83.9% | 0.2% |
| fa=0.5 | 0.9379 | 0.42 | 97.0% | 99.2% | 99.1% | 97.6% | 92.0% | 0.4% |
| fa=1.0 | 0.8295 | 0.98 | 98.1% | 99.4% | 99.4% | 98.6% | 95.0% | 0.4% |
| fa=2.0 | 0.7331 | 1.96 | 98.5% | 99.6% | 99.4% | 98.7% | 96.2% | 0.6% |
| thr=0.5 | 0.5041 | 4.48 | 98.9% | 99.6% | 99.4% | 99.1% | 97.4% | 0.6% |
| thr=0.9 | 0.9018 | 0.56 | 97.4% | 99.3% | 99.2% | 98.1% | 93.1% | 0.4% |

At **fa=0.5** — recall by source (clean): hf_v2: 99.2%
  
Most-triggering confusable words: train-00006-of- 1%

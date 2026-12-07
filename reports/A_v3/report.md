# Akylai wake-word benchmark

Test material: **2501** wake-word utterances (each tested in clean, 15, 5, 0 dB background), **6.49 h** of audio without the wake word, **1145** confusable utterances.  
Detection: fire after 2 consecutive 80 ms frames above threshold, 2.0 s refractory.

![DET](det.png)

## A_v3/best.pt (step 20000)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9963 | 0.00 | 80.0% | 87.6% | 85.6% | 79.1% | 67.5% | 0.1% |
| fa=0.5 | 0.9639 | 0.46 | 88.4% | 94.1% | 91.6% | 87.4% | 80.2% | 0.1% |
| fa=1.0 | 0.8656 | 0.77 | 91.8% | 96.6% | 94.6% | 90.8% | 85.2% | 0.3% |
| fa=2.0 | 0.8054 | 1.70 | 92.9% | 97.1% | 95.4% | 92.1% | 86.9% | 0.5% |
| thr=0.5 | 0.5041 | 6.01 | 95.4% | 98.4% | 97.2% | 94.9% | 91.0% | 1.4% |
| thr=0.9 | 0.9018 | 0.77 | 91.1% | 96.1% | 94.0% | 90.0% | 84.1% | 0.2% |

At **fa=0.5** — recall by source (clean): hf_v2: 95.8%, simonlob_new: 57.3%, cloned: 80.2%
  
Most-triggering confusable words: train-00006-of- 0%

## A_v2/best.pt (step 20000)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9865 | 0.00 | 85.4% | 91.3% | 89.4% | 84.2% | 76.7% | 0.1% |
| fa=0.5 | 0.9499 | 0.46 | 89.2% | 94.0% | 92.4% | 88.4% | 82.1% | 0.3% |
| fa=1.0 | 0.9018 | 0.92 | 90.9% | 94.9% | 93.6% | 90.3% | 85.0% | 0.4% |
| fa=2.0 | 0.8174 | 1.85 | 92.2% | 95.9% | 94.5% | 91.5% | 86.8% | 0.7% |
| thr=0.5 | 0.5041 | 5.24 | 94.7% | 98.0% | 96.4% | 93.7% | 90.6% | 2.0% |
| thr=0.9 | 0.9018 | 0.92 | 90.9% | 94.9% | 93.6% | 90.3% | 85.0% | 0.4% |

At **fa=0.5** — recall by source (clean): hf_v2: 96.8%, simonlob_new: 64.0%, cloned: 39.5%
  
Most-triggering confusable words: cloned 1%, train-00006-of- 0%

## old_crnn (akylay_kws_V_1.pth)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9974 | 0.00 | 1.0% | 2.0% | 1.4% | 0.5% | 0.3% | 0.1% |
| fa=0.5 | 0.9963 | 0.31 | 4.2% | 6.7% | 5.8% | 2.8% | 1.6% | 0.1% |
| fa=1.0 | 0.9949 | 0.77 | 9.7% | 15.6% | 13.2% | 6.2% | 4.0% | 0.5% |
| fa=2.0 | 0.9930 | 1.08 | 15.6% | 24.9% | 20.9% | 10.1% | 6.6% | 0.9% |
| thr=0.5 | 0.5041 | 158.12 | 72.9% | 91.0% | 82.0% | 65.7% | 52.8% | 20.0% |
| thr=0.9 | 0.9018 | 41.30 | 57.9% | 79.1% | 69.0% | 48.6% | 34.8% | 8.2% |

At **fa=0.5** — recall by source (clean): hf_v2: 6.8%, simonlob_new: 5.3%, cloned: 3.7%
  
Most-triggering confusable words: cloned 1%

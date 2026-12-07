# Akylai wake-word benchmark

Test material: **2509** wake-word utterances (each tested in clean, 15, 5, 0 dB background), **6.49 h** of audio without the wake word, **1236** confusable utterances.  
Detection: fire after 2 consecutive 80 ms frames above threshold, 2.0 s refractory.

![DET](det.png)

## A_v4/best.pt (step 12000)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9902 | 0.00 | 77.8% | 85.8% | 83.9% | 76.9% | 64.8% | 0.1% |
| fa=0.5 | 0.9018 | 0.46 | 87.8% | 93.0% | 91.7% | 87.3% | 79.2% | 0.2% |
| fa=1.0 | 0.7331 | 0.92 | 90.9% | 95.5% | 93.7% | 90.5% | 83.8% | 0.6% |
| fa=2.0 | 0.6487 | 1.85 | 92.0% | 96.1% | 94.8% | 91.6% | 85.7% | 0.8% |
| thr=0.5 | 0.5041 | 3.85 | 93.4% | 96.9% | 95.9% | 92.8% | 87.9% | 1.4% |
| thr=0.9 | 0.9018 | 0.46 | 87.8% | 93.0% | 91.7% | 87.3% | 79.2% | 0.2% |

At **fa=0.5** — recall by source (clean): hf_v2: 95.2%, simonlob_new: 38.7%, synth_positives: 87.5%, cloned: 79.0%
  
Most-triggering confusable words: train-00006-of- 1%, train-00007-of- 0%

## A_v3/best.pt (step 20000)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9963 | 0.00 | 79.8% | 87.5% | 85.7% | 78.9% | 67.3% | 0.1% |
| fa=0.5 | 0.9639 | 0.46 | 88.4% | 94.0% | 91.9% | 87.4% | 80.2% | 0.1% |
| fa=1.0 | 0.8656 | 0.77 | 91.9% | 96.5% | 94.6% | 91.1% | 85.5% | 0.2% |
| fa=2.0 | 0.8054 | 1.70 | 92.9% | 97.0% | 95.3% | 92.4% | 86.8% | 0.4% |
| thr=0.5 | 0.5041 | 6.01 | 95.4% | 98.4% | 97.4% | 94.9% | 90.8% | 1.2% |
| thr=0.9 | 0.9018 | 0.77 | 91.2% | 96.1% | 94.1% | 90.3% | 84.3% | 0.2% |

At **fa=0.5** — recall by source (clean): hf_v2: 95.8%, simonlob_new: 57.3%, synth_positives: 62.5%, cloned: 80.2%
  
Most-triggering confusable words: train-00006-of- 0%

## A_v2/best.pt (step 20000)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9865 | 0.00 | 85.3% | 91.0% | 89.1% | 84.3% | 76.6% | 0.1% |
| fa=0.5 | 0.9499 | 0.46 | 89.3% | 93.9% | 92.5% | 88.5% | 82.1% | 0.2% |
| fa=1.0 | 0.9018 | 0.92 | 91.0% | 94.9% | 93.8% | 90.3% | 84.9% | 0.4% |
| fa=2.0 | 0.8174 | 1.85 | 92.2% | 95.8% | 94.8% | 91.6% | 86.8% | 0.6% |
| thr=0.5 | 0.5041 | 5.24 | 94.8% | 98.0% | 96.7% | 93.9% | 90.6% | 1.9% |
| thr=0.9 | 0.9018 | 0.92 | 91.0% | 94.9% | 93.8% | 90.3% | 84.9% | 0.4% |

At **fa=0.5** — recall by source (clean): hf_v2: 96.8%, simonlob_new: 64.0%, synth_positives: 50.0%, cloned: 40.7%
  
Most-triggering confusable words: cloned 1%, train-00006-of- 0%

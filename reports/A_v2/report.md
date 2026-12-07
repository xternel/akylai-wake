# Akylai wake-word benchmark

Test material: **2420** wake-word utterances (each tested in clean, 15, 5, 0 dB background), **6.49 h** of audio without the wake word, **1006** confusable utterances.  
Detection: fire after 2 consecutive 80 ms frames above threshold, 2.0 s refractory.

![DET](det.png)

## A_v2/best.pt (step 20000)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9865 | 0.00 | 87.6% | 93.5% | 91.5% | 86.6% | 78.8% | 0.3% |
| fa=0.5 | 0.9499 | 0.46 | 91.1% | 95.8% | 94.3% | 90.4% | 84.0% | 0.4% |
| fa=1.0 | 0.9018 | 0.92 | 92.6% | 96.4% | 95.2% | 92.0% | 86.7% | 0.6% |
| fa=2.0 | 0.8174 | 1.85 | 93.6% | 97.1% | 95.9% | 93.1% | 88.4% | 0.7% |
| thr=0.5 | 0.5041 | 5.24 | 95.6% | 98.6% | 97.4% | 94.9% | 91.8% | 1.8% |
| thr=0.9 | 0.9018 | 0.92 | 92.6% | 96.4% | 95.2% | 92.0% | 86.7% | 0.6% |

At **fa=0.5** — recall by source (clean): hf_v2: 96.8%, simonlob_new: 64.0%
  
Most-triggering confusable words: train-00007-of- 0%, train-00006-of- 0%

## A_v1/last.pt (step 40000)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9902 | 0.00 | 0.7% | 0.1% | 0.9% | 1.0% | 0.8% | 0.0% |
| fa=0.5 | 0.9018 | 0.46 | 86.8% | 89.3% | 88.3% | 87.0% | 82.7% | 0.2% |
| fa=1.0 | 0.8295 | 0.92 | 88.4% | 90.5% | 89.6% | 88.4% | 85.2% | 0.3% |
| fa=2.0 | 0.7451 | 1.85 | 89.3% | 91.1% | 90.2% | 89.4% | 86.4% | 0.7% |
| thr=0.5 | 0.5041 | 4.62 | 90.6% | 92.4% | 91.1% | 90.4% | 88.6% | 1.2% |
| thr=0.9 | 0.9018 | 0.46 | 86.8% | 89.3% | 88.3% | 87.0% | 82.7% | 0.2% |

At **fa=0.5** — recall by source (clean): hf_v2: 91.9%, simonlob_new: 6.7%
  
Most-triggering confusable words: train-00006-of- 0%, train-00007-of- 0%

## old_crnn (akylay_kws_V_1.pth)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9974 | 0.00 | 1.1% | 2.0% | 1.5% | 0.5% | 0.3% | 0.0% |
| fa=0.5 | 0.9963 | 0.31 | 4.3% | 6.8% | 5.9% | 2.8% | 1.6% | 0.0% |
| fa=1.0 | 0.9949 | 0.77 | 9.9% | 15.7% | 13.5% | 6.3% | 4.0% | 0.2% |
| fa=2.0 | 0.9930 | 1.08 | 16.0% | 25.3% | 21.4% | 10.3% | 6.8% | 0.4% |
| thr=0.5 | 0.5041 | 158.12 | 73.3% | 91.5% | 82.4% | 66.2% | 53.0% | 17.1% |
| thr=0.9 | 0.9018 | 41.30 | 58.5% | 79.8% | 69.9% | 49.3% | 35.1% | 7.1% |

At **fa=0.5** — recall by source (clean): hf_v2: 6.8%, simonlob_new: 5.3%
  
Most-triggering confusable words: none fired

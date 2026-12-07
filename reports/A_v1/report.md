# Akylai wake-word benchmark

Test material: **2633** wake-word utterances (each tested in clean, 15, 5, 0 dB background), **7.02 h** of audio without the wake word, **0** confusable utterances.  
Detection: fire after 2 consecutive 80 ms frames above threshold, 2.0 s refractory.

![DET](det.png)

## A_v1/best.pt (step 2000)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9986 | 0.00 | 0.0% | 0.0% | 0.1% | 0.0% | 0.0% | – |
| fa=0.5 | 0.9259 | 0.43 | 65.9% | 76.8% | 75.4% | 64.2% | 47.3% | – |
| fa=1.0 | 0.8415 | 1.00 | 73.8% | 82.2% | 80.8% | 73.0% | 59.1% | – |
| fa=2.0 | 0.7090 | 1.71 | 77.4% | 84.4% | 83.3% | 77.0% | 64.8% | – |
| thr=0.5 | 0.5041 | 4.28 | 80.3% | 86.4% | 85.0% | 79.9% | 70.0% | – |
| thr=0.9 | 0.9018 | 0.57 | 69.3% | 78.9% | 78.4% | 67.9% | 52.1% | – |

At **fa=0.5** — recall by source (clean): hf_v2: 76.8%

## old_crnn (akylay_kws_V_1.pth)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9974 | 0.00 | 1.2% | 2.5% | 1.7% | 0.5% | 0.3% | – |
| fa=0.5 | 0.9963 | 0.29 | 4.6% | 7.7% | 6.3% | 2.8% | 1.6% | – |
| fa=1.0 | 0.9963 | 0.29 | 4.6% | 7.7% | 6.3% | 2.8% | 1.6% | – |
| fa=2.0 | 0.9949 | 1.14 | 9.9% | 16.5% | 13.4% | 6.0% | 3.9% | – |
| thr=0.5 | 0.5041 | 172.19 | 73.7% | 91.7% | 82.9% | 67.0% | 53.2% | – |
| thr=0.9 | 0.9018 | 49.32 | 58.9% | 80.4% | 70.4% | 49.5% | 35.5% | – |

At **fa=0.5** — recall by source (clean): hf_v2: 7.7%

## A_v1/last.pt (step 40000)

| operating point | threshold | FA/h | recall (mean) | recall clean | recall 15 | recall 5 | recall 0 | confusables firing |
|---|---|---|---|---|---|---|---|---|
| fa=0.1 | 0.9902 | 0.00 | 0.6% | 0.1% | 0.7% | 0.8% | 0.8% | – |
| fa=0.5 | 0.9639 | 0.43 | 11.6% | 6.2% | 10.8% | 14.2% | 15.0% | – |
| fa=1.0 | 0.9018 | 1.00 | 82.4% | 85.1% | 84.3% | 82.4% | 77.7% | – |
| fa=2.0 | 0.8054 | 1.85 | 84.9% | 87.0% | 86.3% | 84.8% | 81.3% | – |
| thr=0.5 | 0.5041 | 6.84 | 88.2% | 89.9% | 89.1% | 88.2% | 85.6% | – |
| thr=0.9 | 0.9018 | 1.00 | 82.4% | 85.1% | 84.3% | 82.4% | 77.7% | – |

At **fa=0.5** — recall by source (clean): hf_v2: 6.2%

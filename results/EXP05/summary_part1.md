# EXP05 Part 1 summary: noisy leads and team logits

- Date: 2026-12-13T19:10:38
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- Noise source: **NSTDB**
- Fold 10 not used; models not retrained; T and thresholds from EXP03

## Model check (clean, all 8 leads)

| seed | max diff vs saved logits | macro AUROC |
|---|---|---|
| 0 | 0.00e+00 | 0.9257 |
| 1 | 0.00e+00 | 0.9264 |
| 2 | 0.00e+00 | 0.9245 |
| 3 | 0.00e+00 | 0.9263 |
| 4 | 0.00e+00 | 0.9254 |

## Quality check (share flagged; test half unless stated)

| group | SNR_dB | version 1 | version 2 | version 2, no em |
|---|---|---|---|---|
| clean leads (tune half) | nan | 0.028 | 0.030 | 0.030 |
| clean leads (tune half) | 6.000 | nan | nan | nan |
| clean leads (tune half) | 0.000 | nan | nan | nan |
| clean leads (tune half) | -6.000 | nan | nan | nan |
| clean leads (tune half) | -12.000 | nan | nan | nan |
| clean leads (test half) | nan | 0.031 | 0.031 | 0.033 |
| clean leads (test half) | 6.000 | nan | nan | nan |
| clean leads (test half) | 0.000 | nan | nan | nan |
| clean leads (test half) | -6.000 | nan | nan | nan |
| clean leads (test half) | -12.000 | nan | nan | nan |
| noisy leads, bw | nan | nan | nan | nan |
| noisy leads, bw | 6.000 | 0.031 | 0.042 | 0.038 |
| noisy leads, bw | 0.000 | 0.066 | 0.167 | 0.148 |
| noisy leads, bw | -6.000 | 0.524 | 0.757 | 0.850 |
| noisy leads, bw | -12.000 | 0.954 | 0.997 | 1.000 |
| noisy leads, ma | nan | nan | nan | nan |
| noisy leads, ma | 6.000 | 0.079 | 0.071 | 0.064 |
| noisy leads, ma | 0.000 | 0.284 | 0.476 | 0.491 |
| noisy leads, ma | -6.000 | 0.503 | 0.964 | 0.953 |
| noisy leads, ma | -12.000 | 0.842 | 0.999 | 0.998 |
| noisy leads, em | nan | nan | nan | nan |
| noisy leads, em | 6.000 | 0.026 | 0.054 | 0.042 |
| noisy leads, em | 0.000 | 0.036 | 0.102 | 0.057 |
| noisy leads, em | -6.000 | 0.169 | 0.562 | 0.330 |
| noisy leads, em | -12.000 | 0.653 | 0.859 | 0.691 |
| noisy leads, all | nan | nan | nan | nan |
| noisy leads, all | 6.000 | 0.045 | 0.056 | 0.048 |
| noisy leads, all | 0.000 | 0.127 | 0.245 | 0.228 |
| noisy leads, all | -6.000 | 0.403 | 0.765 | 0.719 |
| noisy leads, all | -12.000 | 0.811 | 0.949 | 0.891 |

Detector AUROC, clean vs noisy leads (test half):

| detector | all | 6 dB | 0 dB | -6 dB | -12 dB | bw | ma | em |
|---|---|---|---|---|---|---|---|---|
| v2 | 0.922 | 0.798 | 0.926 | 0.974 | 0.990 | 0.926 | 0.942 | 0.899 |
| v2-no-em | 0.915 | 0.798 | 0.915 | 0.964 | 0.983 | 0.929 | 0.947 | 0.871 |

## Noisy logits

| scenario | check 1 max diff (no noisy lead) | mean change with a noisy lead | team AUROC all 8 | time (min) |
|---|---|---|---|---|
| clean | | | 0.9329 | |
| N1-mild | 0.00e+00 | 0.283 | 0.9328 | 0.0 |
| N1-strong | 0.00e+00 | 0.531 | 0.9317 | 0.0 |
| N2-mild | 0.00e+00 | 0.333 | 0.9318 | 0.0 |
| N2-strong | 0.00e+00 | 0.611 | 0.9299 | 0.0 |
| N1-severe | 0.00e+00 | 0.908 | 0.9244 | 10.1 |
| N1-extreme | 0.00e+00 | 1.464 | 0.9056 | 10.3 |
| N2-severe | 0.00e+00 | 1.064 | 0.9154 | 10.0 |
| N2-extreme | 0.00e+00 | 1.642 | 0.8800 | 10.0 |

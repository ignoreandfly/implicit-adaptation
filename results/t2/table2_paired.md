| Method | Base | p vs Base | p vs RFT | SFT | p vs SFT | p vs RFT |
|---|---|---|---|---|---|---|
| Starting model | 37.9 |  |  | 58.2 |  |  |
| RFT (all correct samples) | 42.9 | 0.000 |  | 62.0 | 0.001 |  |
| RFT, label-free (majority vote) | 40.8 | 0.009 | 0.029 | 61.6 | 0.003 | 0.740 |
| RFT on 50 problems | 42.4 | 0.000 | 0.674 | 61.1 | 0.023 | 0.454 |
| ReasonMaxxer, 50 problems | 40.0 | 0.139 | 0.038 | 63.7 | 0.000 | 0.194 |
| ReasonMaxxer, tamed | 42.4 | 0.001 | 0.703 | 61.0 | 0.016 | 0.404 |
| correct - wrong only | 44.7 (lambda 2) | 0.000 | 0.170 | 62.5 (lambda 1) | 0.000 | 0.685 |
| RFT + random split | 43.3 (lambda 0.25) | 0.000 | 0.657 | 61.6 (lambda 0.25) | 0.003 | 0.672 |
| RFT + (correct - wrong) | 43.7 (lambda 1) | 0.000 | 0.520 | 62.0 (lambda 0.5) | 0.002 | 1.000 |
| Instruct (full RL pipeline) | | | | 68.1 | 3.72e-13 | 3.87e-06 |

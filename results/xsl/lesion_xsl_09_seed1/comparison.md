# Lesion study of `xsl_09`

Written by `scripts/xsl/lesion.py`. Cold-started fits on the 5 experiment-grouped folds, popsize 12, maxiter 60, 2 restarts, the budget of `../cv_checks_robust`. Fold seed 1 (`cv_folds(47, 5, seed=1, groups=...)`), optimiser seed 1000. References are refit here on the same folds. k counts every fitted parameter, including lapse and ability_sd.

| variant | what | k | held-out NLL | vs xsl_09 | vs lean | vs xsl_03 | per fold (0-4) |
|---|---|---|---|---|---|---|---|
| xsl_09 | reference, refit here | 15 | 16987.1 | +0.0 | +21.7 | -49.3 | 4211.4, 4062.8, 2475.2, 3396.9, 2840.8 |
| xsl_12 | reference, refit here | 16 | 16987.5 | +0.4 | +22.1 | -48.9 | 4206.0, 4071.2, 2470.3, 3397.5, 2842.4 |
| xsl_03 | reference, refit here | 7 | 17036.4 | +49.3 | +71.0 | +0.0 | 4251.6, 3996.8, 2480.9, 3429.8, 2877.2 |
| inc_uncfam_gamma | reference, refit here | 6 | 17168.8 | +181.7 | +203.4 | +132.5 | 4221.9, 4111.9, 2507.9, 3455.0, 2872.1 |
| lean | pin + no saturation (Mmax off), no object-count decay scaling (p = 0) | 11 | 16965.4 | -21.7 | +0.0 | -71.0 | 4250.5, 4008.2, 2474.8, 3393.0, 2838.9 |
| lean-excl | lean, no claim exclusion or redistribution (xi = 0) | 11 | 16954.9 | -32.2 | -10.5 | -81.5 | 4239.1, 4002.4, 2475.9, 3397.2, 2840.3 |

Held-out NLL summed by experiment family:

| family | n | xsl_09 | xsl_12 | xsl_03 | inc_uncfam_gamma | lean | lean-excl |
|---|---|---|---|---|---|---|---|
| single-condition families | 24 | 8000.6 | 7999.3 | 8096.2 | 8158.5 | 7996.2 | 8002.7 |
| filt | 12 | 4211.4 | 4206.0 | 4251.6 | 4221.9 | 4250.5 | 4239.1 |
| freq369 | 6 | 3206.4 | 3214.6 | 3118.5 | 3209.2 | 3147.6 | 3141.1 |
| temporal_contiguity | 5 | 1568.8 | 1567.6 | 1570.0 | 1579.2 | 1571.1 | 1571.9 |

Fitted parameters across the 5 folds (min - max; * = at a bound on some fold):

- **xsl_09**: d 0.091-0.197, lam 3.24-6*, Mmax 14.3-30*, fl 0.000517-0.287, b 0.205-1.32, s 0.0892-0.316, r 1.81-2.9, ch_dec 0.359-0.905, p -0.407-1.5*, rho 0.109-0.351, th 0.725-0.861, kc 13.8-33, xi 0.91-1*, ability_sd 1.39-1.46
- **xsl_12**: d 0.162-0.199, lam 5.6-6*, Mmax 8.86-21.2, fl 0.00966-0.306, b 0.314-0.888, s 0.0886-0.292, r 1.39-4.23, ch_dec 0.478-1.03, p -0.5-2.93*, rho 0.114-0.331, th 0.727-0.853, kc 15.4-27.8, xi 1-1*, kappa -0.453--0.0216, ability_sd 1.39-1.46
- **xsl_03**: d 0.392-0.441, q 0-0.159*, lam 0.404-0.495, Mmax 1.65-7.99, ch_dec 0.3-0.3*, ability_sd 1.45-1.53
- **inc_uncfam_gamma**: X 0.0745-0.0956, B 2.09-12.9, C 0.994-0.999, gamma 0.735-1.55, ability_sd 1.52-1.66
- **lean**: d 0.128-0.192, fl 0.000321-0.0175, b 0-0.753*, s 0.164-0.375, r 1.74-3*, ch_dec 0.3-0.416, rho 0.131-0.306, th 0.7-0.882, kc 10.8-40*, ability_sd 1.39-1.45
- **lean-excl**: d 0.068-0.113, fl 0.000301-0.00416, b 0.228-0.849, s 0.311-0.469, r 0.878-2.97, ch_dec 0.3-0.347*, rho 0.16-0.428, th 0.822-0.9*, kc 14.1-39.6, ability_sd 1.39-1.46

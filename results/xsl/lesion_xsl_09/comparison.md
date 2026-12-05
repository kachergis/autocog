# Lesion study of `xsl_09`

Written by `scripts/xsl/lesion.py`. Cold-started fits on the 5 experiment-grouped folds, popsize 12, maxiter 60, 2 restarts, the budget of `../cv_checks_robust`. Fold seed 0 (`cv_folds(47, 5, seed=0, groups=...)`), optimiser seed 0. References are taken from `../cv_checks_robust`: `xsl_09`, `xsl_10` (the same theory refit: a direct measure of refit noise), `xsl_08` (its parent, without commitment) and `xsl_03`. k counts every fitted parameter, including lapse and ability_sd.

| variant | what | k | held-out NLL | vs xsl_09 | vs lean | vs xsl_03 | per fold (0-4) |
|---|---|---|---|---|---|---|---|
| xsl_09 | reference (cv_checks_robust) | 15 | 17002.5 | +0.0 | +37.0 | -41.3 | 4211.4, 4075.0, 2953.6, 2633.5, 3129.0 |
| xsl_10 | reference (cv_checks_robust) | 15 | 17007.8 | +5.2 | +42.2 | -36.0 | 4211.4, 4084.1, 2949.3, 2633.3, 3129.7 |
| xsl_08 | reference (cv_checks_robust) | 13 | 17040.5 | +37.9 | +74.9 | -3.3 | 4257.0, 4055.6, 2945.6, 2652.9, 3129.4 |
| xsl_03 | reference (cv_checks_robust) | 7 | 17043.8 | +41.3 | +78.3 | +0.0 | 4251.4, 3996.5, 2964.6, 2663.9, 3167.3 |
| pin | xi = 1, lam = 6 | 13 | 17007.3 | +4.7 | +41.7 | -36.5 | 4213.8, 4077.0, 2953.3, 2633.5, 3129.8 |
| lean | pin + no saturation (Mmax off), no object-count decay scaling (p = 0) | 11 | 16965.5 | -37.0 | +0.0 | -78.3 | 4246.6, 4008.1, 2950.9, 2630.0, 3129.9 |
| lean-boost | lean, no commitment boost (kc = 0) | 10 | 17040.3 | +37.8 | +74.8 | -3.5 | 4281.4, 4023.0, 2960.9, 2639.6, 3135.3 |
| lean-excl | lean, no claim exclusion or redistribution (xi = 0) | 11 | 16960.1 | -42.4 | -5.4 | -83.7 | 4239.1, 4004.9, 2953.4, 2633.8, 3128.9 |
| lean-commit | lean, no commitment (kc = 0, xi = 0) | 9 | 17115.9 | +113.3 | +150.4 | +72.1 | 4304.3, 4035.6, 2976.4, 2660.9, 3138.7 |
| lean-contig | lean, no contiguity trace (r = 0) | 9 | 16983.5 | -19.0 | +18.0 | -60.3 | 4257.2, 4001.6, 2957.3, 2637.8, 3129.6 |
| lean-testcomp | lean, no test-time competition (b = 0) | 10 | 16971.9 | -30.6 | +6.4 | -71.9 | 4249.6, 4009.8, 2949.9, 2628.4, 3134.2 |
| lean-boost-freelam | lean-boost with lam free | 11 | 17040.8 | +38.2 | +75.2 | -3.0 | 4281.3, 4019.7, 2949.9, 2640.3, 3149.5 |
| lean-commit-freelam | lean-commit with lam free | 10 | 17023.5 | +21.0 | +58.0 | -20.3 | 4246.0, 4028.4, 2962.1, 2647.2, 3139.8 |
| core | lean, no claim exclusion and no test-time competition (xi = 0, b = 0) | 10 | 17002.7 | +0.2 | +37.2 | -41.1 | 4250.7, 4033.8, 2951.6, 2632.4, 3134.2 |

Held-out NLL summed by experiment family:

| family | n | xsl_09 | xsl_10 | xsl_08 | xsl_03 | pin | lean | lean-boost | lean-excl | lean-commit | lean-contig | lean-testcomp | lean-boost-freelam | lean-commit-freelam | core |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single-condition families | 24 | 8007.4 | 8006.7 | 8025.4 | 8102.9 | 8007.6 | 8000.3 | 8028.4 | 8005.9 | 8063.3 | 8009.4 | 8001.0 | 8037.5 | 8045.3 | 8006.0 |
| filt | 12 | 4211.4 | 4211.4 | 4257.0 | 4251.4 | 4213.8 | 4246.6 | 4281.4 | 4239.1 | 4304.3 | 4257.2 | 4249.6 | 4281.3 | 4246.0 | 4250.7 |
| freq369 | 6 | 3213.5 | 3221.3 | 3188.0 | 3119.4 | 3215.6 | 3147.7 | 3154.5 | 3143.1 | 3163.3 | 3137.8 | 3149.7 | 3151.4 | 3156.6 | 3172.6 |
| temporal_contiguity | 5 | 1570.2 | 1568.3 | 1570.1 | 1570.0 | 1570.3 | 1570.9 | 1576.0 | 1571.9 | 1584.9 | 1579.1 | 1571.6 | 1570.6 | 1575.5 | 1573.3 |

Fitted parameters across the 5 folds (min - max; * = at a bound on some fold):

- **xsl_09**: d 0.0582-0.192, lam 5.61-6*, Mmax 10-26.8, fl 0.00291-0.308, b 0.249-1.27, s 0.0479-0.308, r 1.63-3, ch_dec 0.403-1.01, p -0.5-1.5*, rho 0.0825-0.411, th 0.713-0.867, kc 12.5-40*, xi 1-1*, ability_sd 1.39-1.49
- **xsl_10**: d 0.102-0.204, lam 4.85-6*, Mmax 5.94-27.4, fl 0.00448-0.449, b 0.192-1.12, s 0.0471-0.365, r 1.37-3*, ch_dec 0.433-1.34, p -0.5-1.5*, rho 0.0759-0.437, th 0.682-0.788, kc 9.85-25.6, xi 1-1*, ability_sd 1.38-1.48
- **xsl_08**: d 0.0767-0.239, q 0-0.84*, lam 0.664-1.26, Mmax 0.364-5.37, fl 0.000121-0.00091, b 0.915-2.84, s 0.767-1.24, r 0.129-0.87, ch_dec 0.386-0.718, p -0.219-1.5*, rho 0.00446-0.432, ability_sd 1.41-1.55
- **xsl_03**: d 0.37-0.453, q 0-0.0945*, lam 0.404-0.512, Mmax 1.62-6.28, ch_dec 0.3-0.3*, ability_sd 1.45-1.54
- **pin**: d 0.0578-0.202, Mmax 10.9-30*, fl 0.00309-0.352, b 0.234-1.3, s 0.0397-0.301, r 1.53-3*, ch_dec 0.406-1.02, p -0.5-1.5*, rho 0.0731-0.413, th 0.694-0.87, kc 10.7-40*, ability_sd 1.38-1.49
- **lean**: d 0.111-0.185, fl 0.000524-0.017, b 0-0.803*, s 0.176-0.351, r 2.07-3*, ch_dec 0.3-0.408*, rho 0.132-0.389, th 0.752-0.859, kc 16.3-40*, ability_sd 1.39-1.48
- **lean-boost**: d 0.0831-0.148, fl 0.00184-0.0147, b 0-2.35*, s 0.228-0.6, r 0.578-1.29, ch_dec 0.416-0.568, rho 0.058-0.46, th 0.2-0.668*, ability_sd 1.44-1.53
- **lean-excl**: d 0.076-0.117, fl 0.000241-0.00421, b 0.227-0.848, s 0.312-0.443, r 1.19-2.9, ch_dec 0.3-0.346*, rho 0.153-0.301, th 0.814-0.9*, kc 14.1-40*, ability_sd 1.39-1.49
- **lean-commit**: d 0.0405-0.221, fl 0.00124-0.019, b 0.0777-3*, s 0.344-0.783, r 0-2.27*, ch_dec 0.39-0.527, rho 0-0.466*, ability_sd 1.42-1.50
- **lean-contig**: d 0.125-0.199, fl 0.000536-0.0111, b 0-0.886*, s 0.189-0.416, ch_dec 0.306-0.404, th 0.72-0.853, kc 10.5-29.1, ability_sd 1.41-1.49
- **lean-testcomp**: d 0.113-0.211, fl 0.00677-0.0368, s 0.179-0.353, r 1.94-3*, ch_dec 0.4-0.58, rho 0.05-0.26, th 0.614-0.868, kc 6.52-40*, ability_sd 1.39-1.49
- **lean-boost-freelam**: d 0.0773-0.311, lam 0.621-6*, fl 0.000214-0.00567, b 0.191-3*, s 0.229-1.93, r 0.523-1.2, ch_dec 0.354-0.555, rho 0.0596-0.489, th 0.2-0.411*, ability_sd 1.41-1.53
- **lean-commit-freelam**: d 0.0635-0.246, lam 0.326-2.28, fl 1.32e-05-0.000231, b 0.257-3*, s 0.591-2.18, r 0.482-2.13, ch_dec 0.332-0.398, rho 0.00968-0.398, ability_sd 1.43-1.51
- **core**: d 0.114-0.193, fl 0.00339-0.0174, s 0.42-0.558, r 1.13-2.56, ch_dec 0.369-0.454, rho 0-0.21*, th 0.888-0.9*, kc 14.7-40*, ability_sd 1.38-1.48

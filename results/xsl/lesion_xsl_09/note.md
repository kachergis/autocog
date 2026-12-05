# Lesion study of `xsl_09` (2026-12-04)

`xsl_09` (commitment-gated claim exclusion with redistributed credit) is the
last step of the generated lineage with a clear held-out gain under cold
grouped CV: −38 NLL on `xsl_08`, 41 ahead of `xsl_03`, with 15 fitted
parameters to `xsl_03`'s 7. Its fold fits leave `xi` (= 1) and `lam` (≈ 6) at
their bounds, and `p`, `Mmax` and `kc` move widely between refits of the same
data. Each variant here pins parameters of `xsl_09` to fixed values in its own
parameter block, so the learner code is unchanged. Every variant is scored as
the generated theories were in [`../cv_checks_robust`](../cv_checks_robust/):
cold-started fits on the 5 experiment-grouped folds, popsize 12, maxiter 60,
2 restarts. Full tables: [`comparison.md`](comparison.md) (held-out NLL per
fold and per experiment family, fitted parameter ranges).

| variant | removed from `xsl_09` | k | held-out NLL | vs `xsl_09` | vs lean |
|---|---|---|---|---|---|
| `xsl_09` | (reference) | 15 | 17,002.5 | 0 | +37.0 |
| `xsl_10` | (the same theory, refit) | 15 | 17,007.8 | +5.2 | +42.2 |
| `xsl_08` | (its parent: no commitment) | 13 | 17,040.5 | +37.9 | +74.9 |
| `xsl_03` | (reference) | 7 | 17,043.8 | +41.3 | +78.3 |
| pin | `xi` = 1, `lam` = 6 | 13 | 17,007.3 | +4.7 | +41.7 |
| **lean** | pin, no saturation (`Mmax`), no object-count decay scaling (`p` = 0) | 11 | **16,965.5** | **−37.0** | 0 |
| lean − exclusion | `xi` = 0 (no claim exclusion, so no redistribution) | 11 | **16,960.1** | −42.4 | −5.4 |
| lean − test competition | `b` = 0 | 10 | 16,971.9 | −30.6 | +6.4 |
| lean − contiguity | `r` = `rho` = 0 | 9 | 16,983.5 | −19.0 | +18.0 |
| core | `xi` = 0 and `b` = 0 together | 10 | 17,002.7 | +0.2 | +37.2 |
| lean − boost | `kc` = 0 (exclusion kept) | 10 | 17,040.3 | +37.8 | +74.8 |
| lean − boost, `lam` free | the same, `lam` refitted | 11 | 17,040.8 | +38.2 | +75.2 |
| lean − commitment | `kc` = `xi` = 0 | 9 | 17,115.9 | +113.3 | +150.4 |
| lean − commitment, `lam` free | the same, `lam` refitted | 10 | 17,023.5 | +21.0 | +58.0 |

k counts every fitted parameter, including lapse and ability_sd. Refit noise
on these folds is about 5 in total (`xsl_09` vs `xsl_10`; at most 9 on one
fold).

## Findings

- **Four of `xsl_09`'s parameters can go, and the theory predicts better
  without them.** Pinning `xi` and `lam` at their bounds costs nothing (+4.7,
  refit noise). Also removing saturation and the object-count scaling of
  decay (lean, 11 parameters) gains 37. The gain is a trade between families:
  lean is 33 worse on the held-out filtering family but 68 better on
  freq369. `p` and `Mmax` fit filtering and extrapolate badly to the
  frequency experiments. These fits do not separate the two parameters.
- **The commitment boost is what carries the theory.** Without commitment
  (with `lam` free), lean loses 58. Without just the boost it loses 75,
  whether `lam` is pinned or free, which is more than removing commitment
  altogether: exclusion forced on without the boost does slightly worse than
  no commitment. With the boost kept, removing exclusion costs nothing
  (−5.4). The boost strengthens a word's dominant object on every exposure
  once that object holds most of the word's association (`th` .75–.90,
  `kc` 10–40).
- **The theory's stated claim is not what earns its fit.** `xsl_09` is named
  for claim exclusion with redistributed credit, and its rationale presents
  redistribution as the new idea. But the step from `xsl_08` added the whole
  commitment mechanism (threshold, boost and exclusion) and widened the
  `lam`, `Mmax` and `kc` bounds. Of that, only the boost matters held out.
- **Competition for objects is needed once, in either form.** Removing test-time
  competition (`b`) or claim exclusion (`xi`) alone costs at most 6; removing
  both (core) costs 37, mostly on freq369. Either mechanism makes one word's
  object less available to another. The theory needs one of them, not both.
- **Contiguity earns 18**, spread over the filtering, single-condition and
  temporal-contiguity families.
- **Removing parameters does not fix identifiability.** In lean and its
  better variants, `kc` still reaches its upper bound (40) on some fold,
  `th` its upper bound (.9) in core and lean − exclusion, and `ch_dec` its
  lower bound (.3) in lean and lean − exclusion. The boost behaves as "a very strong boost for very
  dominant pairs", with its size and threshold trading off. `steep` = 8 is a
  hard-coded constant that may be part of this.

## What this means

The supported content of the top of the lineage is: interference-limited
learning with mutual-responsibility credit (`xsl_01`/`03`), plus a contiguity
trace, plus a commitment boost for dominant word–object pairs, plus one form
of competition between words for objects. That is 10–11 fitted parameters,
against 15 for `xsl_09` and 16 for `xsl_12`. Lean − exclusion (16,960.1) and
lean (16,965.5) score better than any generated theory so far (`xsl_12`
16,978.4).

## Caveats

- **Selection on the test folds.** The pins were chosen from `xsl_09`'s fits
  on these folds, and lean and lean − exclusion were the best of 12 variants
  scored on them. Their gains over `xsl_09` (37–42) are not unbiased
  estimates. What holds up is that removing these parameters does not hurt.
  A replicate on fold seed 1 with a new optimiser seed
  ([`../lesion_xsl_09_seed1`](../lesion_xsl_09_seed1/note.md)) keeps the order (lean − exclusion <
  lean < `xsl_09` ≈ `xsl_12`) with smaller gains (22–32 over `xsl_09`), from the same source
  (freq369 better, filtering worse). It cannot test the freq369 gain independently: the fold
  algorithm holds that family out with nearly the same training set on every seed.
- One fold seed and one budget. Differences under about 10 are noise.
- `lam` was pinned at 6 in every variant except the two "`lam` free" controls.
  That makes the no-commitment lesion 92 too costly, as the control shows.
  Pinning was justified only while commitment was on.
- Lesioning one mechanism leaves its hard-coded constants in the code
  (`q` = .07, `c`, `g`, `eps`, `steep`), so k undercounts each variant's
  degrees of freedom as it does for every generated theory.

## Reproducing

```bash
.venv/bin/python scripts/xsl/lesion.py run --workers 12
.venv/bin/python scripts/xsl/lesion.py report
```

# Lesion study of `xsl_09`: replicate on fold seed 1 (2026-12-04)

The two reduced theories from [`../lesion_xsl_09`](../lesion_xsl_09/note.md), lean (`xsl_09` with
`xi` = 1, `lam` = 6, no saturation, no object-count decay scaling; 11 parameters) and lean − exclusion
(also `xi` = 0), refit with everything else unchanged except two seeds: grouped folds from
`cv_folds(47, 5, seed=1, groups=...)` and differential-evolution seed 1000 (restarts 1000, 1001).
`xsl_09`, `xsl_12` (the best generated theory on seed 0), `xsl_03` and uncfam_gamma (the best
incumbent) are refit on the same folds. Full tables: [`comparison.md`](comparison.md).

**What a second fold seed can test.** Grouped folds are filled largest family first, so on every
seed the filtering family (12 conditions) is fold 0 alone, freq369 (6) is in fold 1 and temporal
contiguity (5) in fold 2. The seed moves only the 24 single-condition experiments: 13 of them change
fold here. The filtering and freq369 folds keep (nearly) the same training data, so for them this is a
refit replicate under a new optimiser seed, not a new split.

| theory | k | held-out NLL, seed 1 | seed 0 | vs lean, seed 1 | vs lean, seed 0 |
|---|---|---|---|---|---|
| lean − exclusion | 11 | **16,954.9** | 16,960.1 | −10.5 | −5.4 |
| lean | 11 | 16,965.4 | 16,965.5 | 0 | 0 |
| `xsl_09` | 15 | 16,987.1 | 17,002.5 | +21.7 | +37.0 |
| `xsl_12` | 16 | 16,987.5 | 16,978.4 | +22.1 | +12.9 |
| `xsl_03` | 7 | 17,036.4 | 17,043.8 | +71.0 | +78.3 |
| uncfam_gamma | 6 | 17,168.8 | 17,171.0 | +203.4 | +205.5 |

Seed-0 values are from [`../lesion_xsl_09`](../lesion_xsl_09/) and
[`../cv_checks_robust`](../cv_checks_robust/). Totals on the two seeds are over different
partitions of the single-condition experiments, so compare the gaps within a seed.

Held-out NLL by family, lean minus `xsl_09`:

| family | seed 1 | seed 0 |
|---|---|---|
| filtering (12) | +39.1 | +35.2 |
| freq369 (6) | −58.8 | −65.8 |
| single-condition (24) | −4.4 | −7.1 |
| temporal contiguity (5) | +2.3 | +0.7 |

## Findings

- **The order replicates**: lean − exclusion < lean < `xsl_09` ≈ `xsl_12` < `xsl_03` < uncfam_gamma.
  The reduced theories, with 11 parameters, are ahead of both 15–16-parameter theories on both seeds.
- **The size of the gain is smaller here**: 22–32 over `xsl_09` (37–42 on seed 0), and 22–33 over
  `xsl_12` (13–18 on seed 0). `xsl_09` itself moved 15 between seeds and `xsl_12` 9, more than the
  5 between `xsl_09` and `xsl_10` on seed 0. The reduced theories moved 0.1 and 5. Fewer unidentified
  parameters, steadier fits.
- **Its source is the same.** Dropping saturation and object-count decay scaling costs 35–39 on held-out
  filtering and gains 59–66 on held-out freq369, on both seeds. The fitted optima are reproducible:
  `xsl_09`'s filtering fold gives 4,211.4 on both seeds and optimiser seeds, lean − exclusion's 4,239.1.
- **Lean − exclusion is ahead of lean on both seeds (5, 10)**: claim exclusion is not needed once
  test-time competition is there.

## Caveats

- This is not independent evidence for the freq369 gain: that family's training set is all but fixed
  by the fold algorithm on any seed, and the reduced theories were chosen after seeing seed 0. The
  grouped folds already hold freq369 out as a family, so only new data (the sealed holdouts, or the
  queued designs run on people) would be an independent test.
- `xsl_01` and the other theories were not refit on seed 1.

## Reproducing

```bash
.venv/bin/python scripts/xsl/lesion.py run --out results/xsl/lesion_xsl_09_seed1 \
    --seed 1 --fit_seed 1000 --variants lean lean-excl \
    --fit_refs xsl_09 xsl_12 xsl_03 inc_uncfam_gamma --workers 12
.venv/bin/python scripts/xsl/lesion.py report --out results/xsl/lesion_xsl_09_seed1 \
    --seed 1 --fit_seed 1000 --refs xsl_09 xsl_12 xsl_03 inc_uncfam_gamma
```

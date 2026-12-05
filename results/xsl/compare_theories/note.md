# Theory-comparison metrics on the XSL theories

`scripts/xsl/compare_theories.py` applies the measures of `compare_models.py`,
`compare_experiments.py` and `explore_revise.py` to 21 theories: the 19 on the gated debate
leaderboard, with corrected tilles in place of the old one, plus `xsl_01` and `xsl_02`, refitted
under the random-ability likelihood in [`../subject_xsl_01_02`](../subject_xsl_01_02/comparison.md)
(full fit 12 / 60 / 3 restarts, warm-started from their binomial fits; cold grouped CV). The
"experiments" are the 47 corpus conditions plus the 9 Phase 3 designs.

- **Predictions** are population-mean accuracies at each theory's random-ability full fit.
- **Design predictions** were recomputed from the current fits. They match the frozen queue
  exactly for every theory except tilles, which was refit.
- **Prior predictive:** 60 uniform draws per theory from its declared bounds, with lapse .001
  and `ability_sd` 1.5 for every theory.
- **Distances** are RMS differences in accuracy, with each condition or design weighted
  equally.

Files: `theories.csv`, `pairwise.csv`, `distances_*.csv`, `experiments.csv`, `revisions.csv`,
`mantel.csv`, `mds_summary.csv`, `predictions.npz`, and the maps `theory_map_*.png`,
`experiment_map.png` and `complexity_vs_heldout.png`.

## 1. Complexity

| | declared free params | code tokens | prior-predictive SD | RMS from people | held-out NLL (stored) |
|---|---|---|---|---|---|
| xsl_14 | 15 | 730 | .273 | .138 | 16,880 (cold grouped 17,001) |
| xsl_09 | 13 | 526 | .248 | .140 | 16,922 (cold grouped 17,003) |
| xsl_04 | 7 | 290 | .219 | .154 | 16,991 (cold grouped 17,049) |
| xsl_03 | 5 | 244 | .097 | .163 | 17,051 (cold grouped 17,044) |
| xsl_02 | 5 | 478 | .245 | .169 | 17,398 (cold grouped) |
| xsl_01 | 4 | 146 | .163 | .171 | 17,135 (cold grouped) |
| uncfam_gamma | 4 | 316 | .204 | .173 | 17,177 (cold grouped 17,171) |
| kachergis | 3 | 307 | .168 | .168 | 17,135 (cold grouped 17,214) |
| fazly | 2 | 219 | .078 | .167 | 17,154 (cold grouped 17,420) |
| tilles (corrected) | 3 | 819 | .173 | .191 | 17,463 (cold grouped) |

- **Rank follows size.** Held-out NLL improves with declared free parameters (Spearman
  −.80 among generated theories, −.92 over all) and with code length (−.86 among generated
  theories). All 21 theories now have a cold grouped score at the robust fold budget. The
  parameter correlation holds (−.89 among generated, −.94 over all, −.71 among the seven
  incumbents) and code length matters less (−.74, −.57): `xsl_01`, the shortest theory, beats
  every incumbent. Cold grouped, the best incumbent is uncfam_gamma (17,171), 43 ahead of
  kachergis.
- **Flexibility does not follow rank** (−.03 among generated theories). Prior-predictive SD
  is about .22–.28 for nearly every generated theory from `xsl_04` on, against .08 for fazly
  and .17 for kachergis. More parameters did not make the later theories more flexible in
  what they can predict. They made them fit better within roughly the same range.
- **`xsl_01` and `xsl_02` bracket the incumbents.** Cold grouped, `xsl_01` is 36 NLL ahead of
  uncfam_gamma, 79 ahead of kachergis and 285 ahead of fazly. `xsl_02` is 264 behind `xsl_01`,
  227 behind uncfam_gamma and 21 ahead of fazly. So not every generated theory beats every
  incumbent: `xsl_02` loses to uncfam_gamma, kachergis and uncfam_attention.
- **`xsl_01` keeps some guessing.** It is the only theory whose lapse does not go to its floor
  (.019), with `g` and `ch_dec` at their bounds: low choice decisiveness plus guessing.
- **No dead parameters.** Every declared parameter is read by `learn`, or by the scorer in the
  case of `ch_dec`. But `lam` and `xi` (plus `Mmax` up to `xsl_11`) fit at their bounds in
  every commitment-gated theory, as the report already notes.

## 2. How similar the theories are

| median RMS distance | corpus fit | designs | prior | code (NCD) |
|---|---|---|---|---|
| generated vs generated | .051 | .070 | .248 | .45 |
| incumbent vs incumbent | .104 | .154 | .595 | .72 |
| generated vs incumbent | .088 | .135 | .358 | .81 |

- **The top cluster behaves as one theory.** `xsl_09` and `xsl_11`–`14` differ by at most
  .018 in accuracy on the corpus and .034 on the designs. For comparison:

  | pair | corpus | designs |
  |---|---|---|
  | kachergis vs fazly | .099 | .149 |
  | xsl_14 vs kachergis | .084 | .131 |

  This matches the CV result that they cannot be ranked against each other.
- **Near-duplicates:**
  - `xsl_10` is `xsl_09` (RMS .0001; they also share their code). Their cold grouped scores,
    17,007.8 and 17,002.5, measure refit noise directly: 5 NLL in total, at most 9 on one fold;
  - kachergis and uncfam_attention are .005 apart.
- **`xsl_02` was a detour.** It is a propose-but-verify theory (tentative hypotheses that are
  confirmed and consolidated), not a refinement of `xsl_01`'s associative learner. Its nearest
  neighbour on the corpus is fazly (.073), and on the designs kachergis and the uncfam models.
  `xsl_03` was written with `xsl_02` as the best theory shown, but behaves almost exactly like
  `xsl_01` (.029 on the corpus, .020 on the designs) while sharing little code with either (NCD
  .66 and .69). The lineage of the leading theories therefore runs kachergis → `xsl_01` →
  `xsl_03`, with `xsl_02` a side branch.
- **The lineage moved away from both incumbent groups.** `xsl_01` and `xsl_03` sit between fazly
  and the kachergis/uncfam group (fazly's nearest neighbours are `xsl_08`, `xsl_04` and `xsl_03`).
  From there the lineage moves to a region of its own.
- **The four spaces agree, except the prior.** Correlation between distance matrices (Mantel
  test, Spearman; all p ≤ .003):

  | spaces | all 21 theories | generated only |
  |---|---|---|
  | corpus vs designs | .89 | .84 |
  | designs vs code | .77 | .77 |
  | corpus vs code | .71 | .82 |
  | prior vs the others | .38–.55 | .49–.70 |

  So code similarity predicts behavioural similarity. The designs order the theories much as
  the corpus does: they separate the same pairs, more strongly.

## 3. Which experiments separate the theories

`disagree_*` in `experiments.csv` is the mean absolute difference in accuracy over the theory
pairs in each group.

- **On average the designs separate theories more than corpus conditions do:** median .082
  against .067 over all pairs, and .096 against .074 between generated theories and
  incumbents.
- **But the most separating experiments are mostly corpus conditions:** 215 (.114), then
  retroactive reappearance (.107), 211, 222 and ME vs co-occurrence (.10 each). The corpus
  already holds strong tests: 221, just below these, was the condition that refutes kachergis
  in Phase 3.
- **Among the generated theories** (now including `xsl_01` and `xsl_02`), order-matched counts
  is the most separating of all 56 experiments, retroactive reappearance 5th, ME 12th and
  synonym 14th.
- **Two designs barely separate the generated theories:**
  - ambiguity at fixed frequency: 38th of 56;
  - object load within arm: 43rd of 56.

  Both were built for `xsl_14` vs kachergis, so they would not separate the top cluster if run.

## 4. Revisions

There are 14 parent → child steps between theories on the leaderboard. Each child's parent is
the best leaderboard theory shown to the generator when the child was written, or the debate's
revision target.

- **Step size:** behavioural distance between parent and child.
- **Progress:** the fall in RMS distance from people.
- **Efficiency:** progress divided by step size. 1 means the step went straight toward the
  data.

| step | behaviour step | code step | progress | efficiency | Δ held-out NLL (warm) | Δ cold grouped |
|---|---|---|---|---|---|---|
| kachergis → 01 | .122 | .71 | −.0025 | −.02 | | −79 |
| 01 → 02 | .091 | .75 | +.0014 | .02 | | +264 |
| 02 → 03 | .085 | .69 | +.0060 | .07 | | −355 |
| 03 → 04 | .054 | .17 | +.0093 | .17 | −59 | +5 |
| 04 → 05 | .016 | .14 | −.0003 | −.02 | +5 | −6 |
| 05 → 06 | .003 | .10 | −.0007 | −.21 | +3 | +19 |
| 04 → 07 | .039 | .16 | +.0034 | .09 | +74 | −2 |
| 07 → 08 | .039 | .10 | −.0033 | −.08 | −4 | −7 |
| 08 → 09 | .044 | .34 | +.0137 | .31 | −140 | −38 |
| 09 → 10 | .0001 | .04 | .0000 | | +0 | +5 |
| 10 → 11 | .013 | .11 | +.0008 | .06 | −8 | +0 |
| 10 → 12 | .016 | .11 | −.0000 | −.00 | −17 | −29 |
| 12 → 13 (debate) | .012 | .19 | +.0010 | .08 | −19 | +15 |
| 13 → 14 (debate) | .007 | .22 | +.0013 | .18 | −6 | +7 |

- **Cold grouped, the held-out gains come in three steps (and perhaps a fourth), not in every
  revision.**

  | | cold grouped held-out NLL |
  |---|---|
  | kachergis | 17,214 |
  | `xsl_01` | 17,135 |
  | `xsl_03`–`08` | 17,040–17,062 |
  | `xsl_09`, `xsl_11`–`14` | 16,978–17,008 |

  `xsl_01` (−79 on kachergis), `xsl_03` (−91 on `xsl_01`) and `xsl_09` (−38 on `xsl_08`) account
  for most of it. Exposure scaling (`xsl_12`, −29 on `xsl_10`, −24 on `xsl_09`) is the only other
  step beyond 20 NLL; it is borderline. Every other step moved held-out NLL by less than 20.
  Refitting the identical theory (`xsl_09` vs `xsl_10`) differs by 5. In particular `xsl_04` (test-time claim competition), which gained 59 on the
  stored warm-random folds and moved closest to people's condition means, gained nothing (+5):
  `xsl_03`–`08` are tied. The stored scores had ranked `xsl_04`–`06` about 60 ahead of
  `xsl_03`, `07` and `08`; cold grouped, all six are within 21. `xsl_04`–`06` lose about 35 on
  the filtering family relative to `xsl_03` and gain on the single-condition experiments.
  `xsl_09`'s 140-point warm gain shrinks to 38, still the clearest step after `xsl_03`.
- **`xsl_03` was the largest held-out gain of any step.** Cold grouped, it is 355 NLL better than
  `xsl_02` and 91 better than `xsl_01`, 170 ahead of kachergis and 65 behind the top cluster's
  best (`xsl_12`). It is the best of all scored theories on the freq369 family (3,119 against
  3,196–3,221 for the top cluster). Its cold grouped score (17,044) is within 7 of its stored
  warm-random one, unlike the top cluster's (72–120 worse); see
  [`../cv_checks_robust`](../cv_checks_robust/comparison.md), where only grouped folds were run
  for it.
- **The first three steps were rewrites.** Each changed the code almost entirely (NCD .69–.75)
  and moved predictions by .085–.122, two to ten times any later step. `xsl_01` is 79 NLL
  better than kachergis held out, yet slightly further from people's mean accuracies (−.0025):
  it gained on the likelihood, which weights people and items, not on condition means.
- **Two steps made almost all the progress toward people's condition means:** `xsl_04`
  (test-time claim competition) and `xsl_09` (commitment). Only `xsl_09`'s also shows held out
  under cold grouped CV. `xsl_09` was also the largest rewrite: code
  distance .34 and 174 more tokens.
- **The other steps were small or went the wrong way.** Apart from 02 → 03 (+.0060, which
  mostly undoes the `xsl_02` detour), none moved accuracy more than .0034 closer to people, and
  five moved further away (01, 05, 06, 08, 12). Efficiency never exceeds
  .31, so most behavioural change was sideways, not toward the data.
- **The debate revisions were large rewrites with little behavioural effect.**
  - Each changed the code a lot (.19 and .22) and the predictions little (.012 and .007).
  - Each added about 80 tokens of code and gained about .001 in RMS distance from people.
  - Under cold grouped CV both got worse (+15 and +7).
- **The two measures can disagree.** `xsl_04` moved .009 closer to people in RMS with no
  cold grouped gain; `xsl_01` moved away in RMS and gained 79. On the stored warm folds `xsl_07`
  looked 74 worse than `xsl_04`, but cold grouped they are level.

## Caveats

- `xsl_01` and `xsl_02` have only cold grouped held-out scores (no stored warm-random ones),
  so the warm Δ held-out NLL is missing for the steps around them.
- Every theory's cold grouped folds used the robust budget (popsize 12, maxiter 60, 2
  restarts). Kachergis and fazly were first scored at 10 / 40 / 2; the larger budget moved
  each by 0.1. Refitting the same theory differs by about 5 (`xsl_09`/`xsl_10`), and there is
  one fold split.
- RMS distance from people weights conditions equally, not by number of people. It is a
  descriptive distance, not the likelihood.
- Prior-predictive draws are uniform on the declared bounds, so some bounds (fazly's
  `beta` up to 20,000) are spread very unevenly over behaviour.
- A parent is the theory the generator was told to build on. The LLM also saw the rest of the
  leaderboard.

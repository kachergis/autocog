# Offline AutoCog for cross-situational word learning: progress report

Status: **draft, 2026-10-19; scoring checks added 2026-11-16, larger-budget rerun 2026-11-19, theory-comparison metrics 2026-12-03.** It covers everything done so far: Phase 0, the
data bridge; Phase 1, theory generation in mode B (the full corpus visible);
re-evaluation under three objectives; Phase 2, a debate between the best
generated theory and the best incumbent; and a first Phase 3 run of
prospective designs that discriminate them. No new data were collected. The
sealed holdouts and mode A (sequential unsealing) have not been used.
Design: [`xsl_offline_proposal.md`](xsl_offline_proposal.md). Branch
`xsl-offline-phase0`.

## Summary

- **What the system does.** An LLM theory generator (Claude Sonnet 5.5 via
  OpenRouter) writes theories of cross-situational word learning. Each theory
  is a prose claim plus a `learn()` function. The loop fits every theory to
  47 adult conditions from the XSLmodels corpus (1,609 people, 31,266 test
  choices) and scores it by cross-validated held-out NLL. It then critiques
  the theory and revises it. The incumbents are the xsl-bakeoff v05 models,
  ported to NumPy and checked against R.
- **Generated theories beat every incumbent.** Under the final objective, a
  per-subject random-ability likelihood, the best theory is `xsl_14`
  (17 parameters). It predicts held-out conditions 255 NLL better than the
  best incumbent, kachergis (16,880.2 vs 17,135.1), and 273 better than fazly
  (17,153.6). It also has the lowest held-out weighted SSE (0.363; fazly
  0.505). The twelve generated theories refitted first under this objective
  (`xsl_03`–`14`) rank above all six incumbents. Under cold grouped CV at
  the robust budget, now run for every theory, the best incumbent is
  uncfam_gamma (17,171.0), not kachergis (17,213.8). `xsl_01` beats it by 36
  NLL; `xsl_02` trails it by 227. `xsl_03`–`08` are 110–131 ahead of it and
  tied with each other (17,040–17,062), and `xsl_09`–`14` are 163–193 ahead.
- **Scoring checks (2026-11-16) confirm the lead over the incumbents but
  not the order at the top.** With cold-started folds, and with folds that
  hold out whole experiments, `xsl_14` stays at least 205 NLL ahead of
  kachergis and fazly. But a cold-started rerun of `xsl_09`–`14` at the
  robust-refit budget puts all five within 25–30 NLL of each other, with an
  order that changes with the split: `xsl_13` is first on random folds and
  `xsl_12` on grouped folds. `xsl_13`'s and `xsl_14`'s leads on the leaderboard
  come mostly from warm-started folds. `xsl_09`–`14` are a tied cluster. The
  weighted SSE had been computed against a median-ability person and is now
  corrected. See *Scoring checks*.
- **One lineage.** Every leading theory descends from `xsl_01` (`xsl_02`, a
  propose-but-verify theory, was a side branch that `xsl_03` reversed). The lineage
  adds mutual-responsibility credit and interference instead of global
  forgetting (`xsl_01`), test-time claim competition (`xsl_04`), contiguity
  (`xsl_07`/`08`), and commitment with redistributed credit (`xsl_09`). It
  then adds exposure scaling (`xsl_12`) and the two debate revisions
  (`xsl_13`, `xsl_14`). From `xsl_09` on, all variants are within about 40
  held-out NLL of each other. Cold grouped, only three steps show a clear
  held-out gain: `xsl_01` (−79 on kachergis), `xsl_03` (−91 on `xsl_01`) and
  `xsl_09` (−38 on `xsl_08`), with exposure scaling (`xsl_12`, −29) borderline.
  Refitting the identical `xsl_09`/`xsl_10` differs by 5. `xsl_03`–`08` are tied, so test-time claim competition
  and contiguity are not established improvements either.
- **Theory-comparison metrics (2026-12-03) explain the tie.** Measured on
  their predictions, `xsl_09` and `xsl_11`–`14` differ by at most .018 in
  accuracy on the corpus, against .099 between kachergis and fazly. Held-out
  rank tracks parameter count and code length, not flexibility. Two
  revisions (`xsl_04`, `xsl_09`) made nearly all the progress toward people's
  condition means, but only `xsl_09`'s holds up in cold grouped held-out NLL;
  the debate revisions were large code rewrites with little
  behavioural effect. The first three steps (kachergis → `xsl_01` → `02` →
  `03`) were full rewrites that moved predictions two to ten times as much as
  any later step. See *Theory comparison*.
- **A lesion study of `xsl_09` (2026-12-04) shrinks it.** Pinning `xi` and
  `lam` at their bounds and removing saturation (`Mmax`) and object-count
  decay scaling (`p`) leaves 11 parameters and does not hurt held out:
  16,965.5, against 17,002.5 for `xsl_09`. That gain was selected on the
  same folds, so it is not an unbiased estimate. What carries the theory is
  the commitment boost for dominant word–object pairs: without it the
  reduced theory loses 75. Claim exclusion with redistributed credit, the
  idea `xsl_09` is named for, adds nothing once the boost is there. The
  theory needs one form of competition between words for objects, either
  claim exclusion or test-time competition, but not both. Bound-hitting
  parameters remain (`kc`, `th`). A replicate on a second fold and optimiser
  seed keeps the order with smaller gains (22–32 over `xsl_09`, 22–33 over
  `xsl_12`). See *Lesion study of `xsl_09`*.
- **Individual differences, not guessing.** Once each person's ability is
  modelled (spread 1.4–1.6 logits), every theory puts the guessing rate at
  its floor, in every cross-validation fold. The high guessing rates fitted
  under earlier objectives (.14–.46) were absorbing differences between
  people.
- **The objective matters.** The first objective was a multinomial over all
  objects. 71–80% of its likelihood was about which wrong object people
  chose, and fits traded item accuracy for it. The binomial item-accuracy
  objective reproduces the xsl-bakeoff ranking of the incumbents exactly.
  The random-ability objective changes it again: fazly is 2nd of 16 under
  the binomial but 14th of 19 under random ability, below every generated
  theory.
- **Phase 2 found a persistent failure.** In six debate rounds, `xsl_12`/`14`
  won every query on load and ambiguity. Examples are the cost of an extra
  object per trial and the floor in high-ambiguity designs, where fazly is up
  to 16 SE off. Fazly won every query on repetition. In the filtering
  experiments people gain about .17 from late repetitions, whatever their
  number of early exposures. The commitment-gated family predicts about .04
  once early exposures are present. Two revisions were accepted on overall
  fit (`xsl_13`, `xsl_14`) but did not fix it. Under a stricter gate that
  required closing the lost query, none of 9 candidates passed. The
  candidates that moved the query most cost 31–34 held-out NLL. Within this
  family, fitting the repetition effect costs fit elsewhere.
- **Phase 3 queued three new experiments** for `xsl_14` vs fazly, each at
  power ≥ .96 with 50 people per arm. The strongest is a retroactive
  interference test. 18 word–object pairs are learned; then half of the
  objects reappear with new words. Every theory that updates only the words
  heard (fazly, kachergis, uncfam) predicts no cost to the old pairs. Every
  interference theory (`xsl_03`–`14`, tilles) predicts a cost of .13–.33. A
  synonym test splits fazly from xsl_14 and kachergis. A load test is largely
  answered by the existing corpus already. Three more designs, for
  kachergis vs fazly (power ≥ .98), all use one word per trial: fazly's
  competition acts only between the words on a trial, so it reduces to
  counting there. One of them, a trial-order design, also splits kachergis
  from the generated theories, which predict the opposite sign. For xsl_14
  vs kachergis, 3 designs were accepted, but the corpus already largely
  answers two of them. Across the nine queued designs, two separate all
  three theories at once: trial order, and mutual exclusivity with known
  objects. This makes them the best candidates for a human run, together
  with retroactive reappearance.
- **Process lessons.**
  - Single-start fits left larger theories up to 421 NLL from their optimum,
    so fitting needs restarts and warm starts.
  - BIC on the group likelihood admitted overfitting, so the accept gate
    uses cross-validated NLL.
  - The generator copied fitted values into "fixed" constants. This leaked
    held-out data, so such constants are now refitted.
  - Fitting can switch off a mechanism the debate asked for, so a debate
    revision gate has to test the query, not just the NLL.
- **Cost:** about $8.4 of LLM calls in logged tokens across 12 generator
  rounds, 6 debate rounds and 10 design proposals. All re-evaluation was local computation.

## Steps taken

| date | step | commits |
|---|---|---|
| 10-14 | **Phase 0, data bridge.** Rscript export of `xsl_datasets`, the sealed holdouts, the v05 incumbent fits and R reference predictions → `data/xsl/`. NumPy ports of baseline and kachergis match R to ≤ 2.2e-13 on all 47 conditions. An Rscript bridge reproduces v05 `ModelPerf`. | `ba13e1a7` |
| 10-14 | **Phase 1, generator loop.** `XSLTheory` (prose + `learn`), fitting (differential evolution with a fitted guessing rate), 5-fold CV over conditions, prompts, a critic, and an accept gate. | `0e2b189f` |
| 10-14 | Rounds 1–6 under a BIC gate (multinomial objective, XSLmodels `2999e8b`). Guards added: shuffled indices, a no-tool-call rule, and a 32k output cap after one runaway reply. | `1f19199d`–`fd6bfefc` |
| 10-14 | **Accept gate → held-out NLL** (BIC admitted `xsl_05`/`06`, which generalised worse), then rounds 7–9. | `e8343260`, `2e7f9a91` |
| 10-14 | Re-export at XSLmodels `e70c10c` (the v05 pin, including PR #31's fix of the 211/214 test alternatives). `ch_dec` applied on m-AFC tests. NumPy ports of the five-model v05 panel. | `cfff5512`, `ea9f4f55` |
| 10-14/15 | **Binomial item-accuracy objective**, and a re-score of all 16 theories under it. | `709fbea9`, `86fa6286` |
| 10-15 | **Robust fitting**: multi-start, warm starts and parallel populations. Top 10 refit; guessing rate ≤ .10 sensitivity check. | `d6aadb05`–`01c40b7e` |
| 10-16 | **Per-subject data and the random-ability likelihood**: logit-normal person offsets with a fitted SD, integrated per person. Top 10 refit robustly. | `e3b8433c`, `714c49d3` |
| 10-17 | Random ability made the default objective. Rounds 10–12 with the full incumbent field on the leaderboard. A labelling bug was found and fixed. **Leakage through pinned constants** was found: `xsl_10`–`12` were refit honestly, and the loop now refits pinned copies. | `e5ab5867`–`e015aee6` |
| 10-17/18 | **Phase 2, corpus-query debate** (`xsl_12` vs fazly), rounds 1–3: `xsl_13` and `xsl_14` accepted. | `40360e68`, `f91110d4` |
| 10-18/19 | **Query gate** (`--gate nll_and_query`) and gated rounds 4–6: nothing accepted. | `0b35b8a6`, `db8214f3` |
| 10-19 | **Phase 3, prospective designs** (`xsl_14` vs fazly): an LLM-written design generator, a power simulation at N = 50 and a frozen queue. 3 designs accepted from 4 proposals. | `767303cb` |
| 10-19 | Phase 3 for kachergis vs fazly and for `xsl_14` vs kachergis: 3 designs accepted from 3 proposals in each. | `e49ec54c` |
| 11-16 | **Scoring checks**: wSSE corrected to the population-mean prediction; cold-start and grouped-by-experiment CV for four theories. | `8740f84e`, `f01705b1` |
| 11-17/19 | Cold-start CV of `xsl_09`, `xsl_11`–`14` at the robust-refit budget, random and grouped folds. | `00c88f8d` |
| 11-19 | Cold-started, grouped CV made the default accept gate; CV results record their scheme. | `04f3fa80` |
| 11-19 | tilles port, incumbent entry and R bridge moved to the corrected XSLmodels `tilles()`; refit and scored cold-grouped. | `20826a50`, `e5fd145b`, `d189321e` |
| 12-03 | **Theory-comparison metrics**: complexity, prediction and code similarity, experiment discrimination and revision steps for all 19 theories. | `2576499c` |
| 12-03 | `xsl_01`, `xsl_02` refit under random ability (cold grouped CV) and added to the comparison (21 theories). | `b4e5e040` |
| 12-03 | Cold grouped CV of `xsl_03` at the robust-refit budget (17,043.8). | `8ea7be97` |
| 12-03 | Cold grouped CV of `xsl_04`–`08` at the robust-refit budget: `xsl_03`–`08` tied at 17,040–17,062. | `842d58c2` |
| 12-03 | Cold grouped CV of `xsl_10`, the same theory as `xsl_09`: 17,007.8 vs 17,002.5, a direct measure of refit noise. | `08295b3a` |
| 12-04 | **Lesion study of `xsl_09`**: 12 variants with parameters pinned, cold grouped CV. 11 parameters do as well as 15; the commitment boost carries the theory. | `5c449a1d` |
| 12-04 | Cold grouped CV of the six other incumbents at the robust budget: uncfam_gamma (17,171.0) is the best incumbent, 43 ahead of kachergis; `xsl_01` beats it by 36. | `fc1510e7` |
| 12-04 | Lesion replicate on fold seed 1, optimiser seed 1000: the reduced theories stay 22–32 ahead of `xsl_09` and `xsl_12`. | (this commit) |

| run | what | directory |
|---|---|---|
| generation | 9 rounds of LLM theory generation (multinomial objective, `2999e8b`) | [`results/xsl/mode_b/`](../results/xsl/mode_b/) |
| re-score | all 16 theories refit and cross-validated, binomial objective, `e70c10c` | [`results/xsl/binomial_e70c10c/`](../results/xsl/binomial_e70c10c/) |
| robust | top 10 refit with warm-started multi-start fits | [`results/xsl/binomial_e70c10c_robust/`](../results/xsl/binomial_e70c10c_robust/) |
| sensitivity | top 7 refit with the guessing rate capped at .10 | [`results/xsl/binomial_e70c10c_lapse10/`](../results/xsl/binomial_e70c10c_lapse10/) |
| random ability | top 10 refit on per-subject responses (robust fits) | [`results/xsl/subject_e70c10c_robust/`](../results/xsl/subject_e70c10c_robust/) |
| generation 2 | rounds 10–12 (`xsl_10`–`12`) under random ability | [`results/xsl/mode_b_subject/`](../results/xsl/mode_b_subject/) |
| honest re-evaluation | `xsl_10`–`12` with their hard-coded parameters freed | [`results/xsl/mode_b_subject_unpinned/`](../results/xsl/mode_b_subject_unpinned/) |
| debate | Phase 2, rounds 1–3 (`xsl_13`, `xsl_14`) | [`results/xsl/debate_xsl_12_vs_inc_fazly/`](../results/xsl/debate_xsl_12_vs_inc_fazly/) |
| gated debate | rounds 4–6 under the query gate; holds the current full leaderboard | [`results/xsl/debate_xsl_12_vs_inc_fazly_gated/`](../results/xsl/debate_xsl_12_vs_inc_fazly_gated/) |
| designs | Phase 3: queue of accepted designs with frozen predictions, `xsl_14` vs fazly | [`results/xsl/designs_xsl_14_vs_inc_fazly/`](../results/xsl/designs_xsl_14_vs_inc_fazly/) |
| designs 2 | the same for kachergis vs fazly | [`results/xsl/designs_kachergis_vs_inc_fazly/`](../results/xsl/designs_kachergis_vs_inc_fazly/) |
| designs 3 | the same for `xsl_14` vs kachergis | [`results/xsl/designs_xsl_14_vs_kachergis/`](../results/xsl/designs_xsl_14_vs_kachergis/) |
| scoring checks | wSSE recomputation; cold-start and grouped CV of four theories | [`results/xsl/cv_checks/`](../results/xsl/cv_checks/) |
| scoring checks 2 | cold-start and grouped CV of `xsl_09`, `xsl_11`–`14` at the robust-refit budget; grouped only for `xsl_03`–`08`, `xsl_10` and the incumbents | [`results/xsl/cv_checks_robust/`](../results/xsl/cv_checks_robust/) |
| corrected tilles | tilles refit with the corrected model, cold-grouped CV against the old port | [`results/xsl/tilles_corrected/`](../results/xsl/tilles_corrected/) |
| early theories | `xsl_01`, `xsl_02` refit under random ability, cold-grouped CV | [`results/xsl/subject_xsl_01_02/`](../results/xsl/subject_xsl_01_02/) |
| theory comparison | complexity, similarity, experiment discrimination and revision steps | [`results/xsl/compare_theories/`](../results/xsl/compare_theories/) |
| lesion | `xsl_09` with parameters pinned to remove mechanisms, cold-grouped CV | [`results/xsl/lesion_xsl_09/`](../results/xsl/lesion_xsl_09/) |
| lesion replicate | the reduced theories and four references on fold seed 1, optimiser seed 1000 | [`results/xsl/lesion_xsl_09_seed1/`](../results/xsl/lesion_xsl_09_seed1/) |

## Setup

| | |
|---|---|
| Data | `xsl_datasets`: 47 adult conditions exported from XSLmodels `e70c10c` to `data/xsl/`. The holdouts (`benitez2020`, `kachergis_initial_accuracy`, `suanda2014`, `koehne2013`) are sealed and unused. |
| Per-subject data | Each person's 0/1 test responses per condition, exported from XSLmodels `data-raw` (1,609 people, no missing responses). Every condition's per-item accuracy and `n_subj` are reproduced exactly. |
| Theory format | A prose claim plus `learn(params, trials, n_words, n_objects) → association matrix`, with a power-Luce test choice (`ch_dec`, if declared). Indices are shuffled before `learn` sees them, so the corpus's "word i ↔ object i" convention cannot be exploited. |
| Objective (final) | **Random ability**: person s has an offset u_s ~ N(0, `ability_sd`²) on the log-odds of the theory's predicted accuracy. Each person's likelihood is integrated over u_s, using exact flat tails plus composite Gauss–Legendre panels (within 1.4e-7 per person of a dense grid). `ability_sd` and the guessing rate `lapse` are fitted and counted in k. |
| Earlier objectives | **Multinomial** over all objects (generation rounds 1–9). **Binomial**: each item's correct count out of n. See *Why the objective changed*. |
| Fitting | Differential evolution. Robust fits use 3 starts, the first warm-started from the previous fit; each CV fold uses 2 starts warm-started from the full-corpus fit. New candidates warm-start from the running best and the leaderboard. |
| Score | Held-out NLL from 5-fold cross-validation over conditions, with the same split for every theory. Weighted SSE of held-out item accuracy is reported alongside. The leaderboard's folds are warm-started and randomly split; see *Scoring checks* for cold-started and grouped variants. Since 2026-11-19 the accept gate and the runners default to cold-started folds grouped by experiment family (`--cv_scheme cold-grouped`, 2 restarts per fold); each CV records its scheme, and theories scored under another scheme are re-scored before any comparison. |
| Incumbents | NumPy ports of the xsl-bakeoff v05 panel (fazly, uncfam_gamma, uncfam_attention, tilles, Bayesian_decay) plus kachergis and a co-occurrence baseline. Each matches XSLmodels on all 47 conditions at its v05 fit. Hypothesis-testing models (propose-but-verify, pursuit) are not included: too slow to fit. |

## Current leaderboard

All theories under the random-ability likelihood, ranked by held-out NLL
(5-fold CV over conditions). k counts free parameters, including `lapse` and
`ability_sd`. "Gap" is held-out minus full-corpus NLL: a large gap means
overfitting, or folds landing in different optima.

| rank | theory | k | held-out NLL | held-out wSSE | gap | at a bound |
|---|---|---|---|---|---|---|
| 1 | `xsl_14` competition-scaled returns + pair-count commitment gain | 17 | **16,880.2** | **0.363** | +34 | `lam`, `xi` |
| 2 | `xsl_13` commitment-protected, consistency-scaled exclusion | 18 | 16,886.6 | 0.373 | +36 | `lam`, `xi`, `kappa`, `pg` |
| 3 | `xsl_12` commitment-gated exclusion + exposure scaling | 16 | 16,905.5 | 0.388 | +51 | `lam`, `xi` |
| 4 | `xsl_11` + count-based familiarity at test | 16 | 16,913.6 | 0.390 | +53 | `lam`, `Mmax`, `xi` |
| 5 | `xsl_09` commitment-gated claim exclusion | 15 | 16,921.7 | 0.394 | +59 | `lam`, `Mmax`, `xi` |
| 6 | `xsl_10` (= `xsl_09` once its pinned values are freed) | 15 | 16,922.0 | 0.394 | +59 | `lam`, `Mmax`, `xi` |
| 7 | `xsl_04` interference + test-time claim competition | 9 | 16,991.3 | 0.450 | +44 | `Mmax` |
| 8 | `xsl_05` + repetition boost | 10 | 16,995.9 | 0.449 | +34 | |
| 9 | `xsl_06` + consolidation protection | 11 | 16,998.6 | 0.446 | +33 | |
| 10 | `xsl_03` load-scaled absent-alternative interference | 7 | 17,050.6 | 0.483 | +38 | `q`, `ch_dec` |
| 11 | `xsl_08` decaying-trace contiguity interference | 13 | 17,061.6 | 0.464 | +115 | `q` |
| 12 | `xsl_07` soft-sharpness interference + contiguity | 11 | 17,065.7 | 0.471 | +130 | `b` |
| 13 | kachergis (Kachergis, Yu & Shiffrin 2012) | 5 | 17,135.1 | 0.564 | +34 | |
| 14 | fazly (Fazly, Alishahi & Stevenson 2010) | 4 | 17,153.6 | 0.505 | +24 | |
| 15 | uncfam_attention ‡ | 5 | 17,170.3 | 0.564 | +70 | |
| 16 | uncfam_gamma | 6 | 17,177.2 | 0.587 | +102 | |
| 17 | tilles (Tilles & Fontanari 2012) ‡ | 5 | 17,357.2 | 0.651 | +44 | |
| 18 | Bayesian_decay ‡ | 5 | 17,657.3 | 0.714 | +54 | `ch_dec` |
| 19 | co-occurrence baseline ‡ | 2 | 19,568.7 | 1.185 | +133 | |

‡ Standard fit, not a robust multi-start refit. The tilles row is the old
model; the corrected model (next step 0b) scores 17,293.0 full-corpus NLL
against 17,313.6 and is still 17th. Every theory except the
baseline fits `lapse` to its .001 floor (baseline: .35), so it is not listed
under "at a bound". `ability_sd` is 1.43–1.59 for every theory. The wSSE column compares the
population-mean prediction with human mean accuracy (corrected 2026-11-16;
earlier versions of this report used a median-ability person's accuracy,
which gave 0.400 for `xsl_14`, 0.504 for fazly and 0.689 for kachergis).

- **Two criteria, one winner.** Among incumbents, kachergis is ahead of
  fazly on held-out NLL (by 18, within noise) and behind it on held-out wSSE
  (0.564 vs 0.505). An earlier version of this report made much more of this
  disagreement; two thirds of the wSSE gap came from the scoring error
  described above. The generated theories from `xsl_09` on lead on both
  criteria.
- **Over-parameterised.** The commitment-gated family fits `lam` and `xi` at
  their upper bounds in every version, and `Mmax` too through `xsl_11`.
  Its predictions are validated, but its parameter estimates are not
  interpretable until it is reparameterised.
- **Parameters change meaning with the objective.** Under random ability,
  fazly's fit (`lambda` .147, `beta` 21.8) returns almost exactly to the
  xsl-bakeoff SSE fit. uncfam_gamma's familiarity exponent flips from .69 to
  1.44. kachergis settles at B ≈ 5, between the two optima it alternated
  between under the binomial.

## Scoring checks (2026-11-16)

A review of the scoring raised three concerns. Each was tested on `xsl_14`,
`xsl_09`, kachergis and fazly, then the top cluster was rerun at a larger
budget; tables and code are in [`results/xsl/cv_checks/`](../results/xsl/cv_checks/)
and [`results/xsl/cv_checks_robust/`](../results/xsl/cv_checks_robust/).

1. **Weighted SSE.** Under the random-ability objective it compared the
   accuracy of a median-ability person with the human mean. It now uses the
   population-mean prediction, recomputed for all 19 theories from stored
   parameters. The leaderboard order (held-out NLL) is unaffected.
2. **Warm-started folds.** Every CV fold had been started from the
   full-corpus fit, which has seen the held-out conditions.
3. **Non-independent folds.** The 12 filtering conditions and the freq369
   variants were spread over all five folds, so each was predicted from fits
   that saw its siblings.

Grouped folds keep each experiment family in one fold: the 12 filtering
conditions; the six frequency × contextual-diversity conditions (`freq369*`
plus the two `*_x8_*` schedules); and the five temporal-contiguity
reorderings. Every other condition is its own group. Cold fits use the
leaderboard's per-fold budget (popsize 10, maxiter 40, 2 restarts, no warm
start):

| held-out NLL | warm start, random folds (leaderboard) | cold start, random folds | cold start, folds grouped by experiment |
|---|---|---|---|
| `xsl_14` | 16,880.2 | 16,914.6 | 17,008.5 |
| `xsl_09` | 16,921.7 | 16,929.9 | 16,983.3 |
| kachergis | 17,135.1 | 17,167.9 | 17,213.7 |
| fazly | 17,153.6 | 17,153.8 | 17,419.6 |

That budget left `xsl_14`'s cold fits 32 NLL short of the warm training
optimum, so the top cluster (`xsl_09`, `xsl_11`–`14`) was rerun cold at the
robust-refit budget (popsize 12, maxiter 60, 2 restarts; about 61 CPU-hours):

| held-out NLL | warm start, random folds (leaderboard) | cold start, random folds | cold start, grouped folds |
|---|---|---|---|
| `xsl_14` | 16,880.2 | 16,908.1 | 17,000.7 |
| `xsl_13` | 16,886.6 | **16,902.4** | 16,993.8 |
| `xsl_12` | 16,905.5 | 16,906.6 | **16,978.4** |
| `xsl_11` | 16,913.6 | 16,916.2 | 17,007.9 |
| `xsl_09` | 16,921.7 | 16,927.8 | 17,002.5 |

The incumbents were later (2026-12-04) rerun cold on the grouped folds at the
same budget (tilles, corrected, had been already):

| held-out NLL, cold, grouped folds, robust budget | k | NLL | vs `xsl_03` (17,043.8) |
|---|---|---|---|
| uncfam_gamma | 6 | 17,171.0 | +127.2 |
| kachergis | 5 | 17,213.8 | +170.0 |
| uncfam_attention | 5 | 17,233.1 | +189.3 |
| fazly | 4 | 17,419.7 | +375.9 |
| tilles (corrected) | 5 | 17,463.1 | +419.3 |
| Bayesian_decay | 5 | 17,739.3 | +695.5 |
| baseline | 2 | 24,084.4 | +7,040.6 |

The larger budget changes nothing for kachergis and fazly (+0.1 each). But
uncfam_gamma, not kachergis, is the best incumbent cold grouped, 43 ahead of
kachergis. It is as good as the top cluster on the held-out filtering family
(4,222 vs 4,206–4,225) and loses on the single-condition families.

- **The lead over the incumbents holds.** `xsl_14` is at least 205 NLL ahead
  of both in every variant. A bootstrap over conditions on the leaderboard
  scores gives 95% intervals of −381 to −139 against kachergis and −393 to
  −166 against fazly.
- **The order inside the top cluster does not hold.** Cold-started at the
  larger budget, `xsl_09`–`14` span 25 NLL on random folds and 30 on grouped
  folds. `xsl_13` is first on random folds and `xsl_12` on grouped folds,
  22 ahead of `xsl_14`. `xsl_09`'s position moves with the budget: at the
  smaller budget it led `xsl_14` by 25 under grouped folds, at the larger
  one it trails by 1.9 with almost the same training NLL. Fold-level
  optimiser noise of about 20 NLL is as large as the gaps. The
  exposure-scaling step and the two debate revisions are therefore not
  established improvements.
- **Warm starts inflated the newest theories most.** Cold minus warm
  held-out NLL is +28 for `xsl_14` and +16 for `xsl_13`, but only +1 to +6
  for `xsl_09`, `xsl_11` and `xsl_12`. Most of `xsl_14`'s 25–42 lead over
  those three on the leaderboard is the warm start. `xsl_14`'s cold fits
  still end 16 NLL short of its warm training optimum, so part of its +28
  may be optimiser shortfall rather than leakage. Kachergis's leaderboard
  value was optimistic by about 30: in one fold the cold fit found a better
  training optimum that predicts worse.
- **Fazly's fit to the filtering experiment depended on sibling
  conditions.** With that experiment held out whole it loses 266 NLL, almost
  all of it there (4,571 against 4,212–4,295 for the other three). The
  Phase 2 finding that fazly matches the late-repetition gain holds for a
  fazly fitted to other filtering conditions. Kachergis then leads fazly by
  206; with cold random folds fazly leads by 14. Their order is not settled.
- **Limits of these checks.** One fold seed and one grouping; the
  12-condition filtering fold dominates the grouped score; seven of 19
  theories were refitted (`xsl_09`, `xsl_11`–`14`, kachergis, fazly), and
  the incumbents only at the smaller budget.

## How the theories evolved

All leading theories descend from `xsl_01`. `xsl_02` (propose-but-verify
hypotheses with staged consolidation) was a detour: `xsl_03`, written with it
as the best theory, behaves almost exactly like `xsl_01`. What each step added:

1. **Mutual-responsibility credit (`xsl_01`).** A word's credit is split over
   the objects present, and each object's credit over the words present, in
   proportion to sharpened current strength. A pair gains the product of the
   two shares: soft mutual exclusivity and explaining-away during learning.
2. **Interference instead of global forgetting (`xsl_01` onward).** Only the
   links of words and objects on the current trial decay; later versions
   decay only their links to *absent* partners, at a rate that grows with
   trial load.
3. **Test-time claim competition (`xsl_04`).** At test, an object strongly
   claimed by other words is a poorer referent. This was the largest step
   under the multinomial objective. Under the accuracy objective it fits to
   zero in `xsl_04`–`06` and is active only alongside soft sharpening.
4. **Soft sharpening and temporal contiguity (`xsl_07`, `xsl_08`).** The
   sharpening exponent is fitted (≈ 0.7). Pairs repeated from the previous
   trial get amplified credit; in `xsl_08` this is a fading trace.
5. **Commitment with redistributed credit (`xsl_09`).** A word forms a graded
   working hypothesis once its strongest object dominates. The committed
   pair is strengthened, its object is withdrawn from the other words on the
   trial, and their credit is redistributed. This was the decisive step:
   about 70 held-out NLL ahead of the next family.
6. **Exposure scaling (`xsl_12`).** Encoding efficiency scales with a word's
   accumulated exposure. `kappa` fits at −0.41, meaning diminishing returns.
   `xsl_11`'s alternative, a weak count-based familiarity trace at test,
   helps less.
7. **Debate revisions (`xsl_13`, `xsl_14`).** `xsl_13` adds increasing returns
   for committed words and shields committed links from erosion; its `kpos`
   fits to .04, effectively off. `xsl_14` scales the diminishing returns by
   how ambiguous a word's association row is (inverse Simpson index), and
   makes the committed gain grow with the pair's own co-occurrence count
   (`kpos` .20, `kappa` −0.90).

Generation rounds 1–9 ran under the multinomial objective and rounds 10–12
under random ability. Appendix B has the round-by-round trajectory.

## Findings

### Why the objective changed

For n-AFC tests the multinomial likelihood splits exactly into two terms: an
accuracy term (binomial: correct or not) and a which-wrong-object term. In
the generation runs the latter made up 71–80% of the NLL, so fits traded
item-level accuracy for confusion structure. For example, kachergis fitted
this way predicted .41 accuracy on the hardest conditions, where people
score .16. The binomial objective scores accuracy directly, weighting each
item by its sample size (SSE does not). Under it, the incumbents' full-corpus
ranking is exactly the xsl-bakeoff v05 SSE ranking.

The binomial treats all choices as independent, though. Its fitted guessing
rates (.14–.38) were large, and capping them changed the ranking (Appendix
A). The random-ability likelihood models between-person variability
directly. With it, no theory needs any guessing (`lapse` at its .001 floor
in every fold of every theory, one `xsl_03` fold at .008). People differ by
roughly ±1.5 on the log-odds of their accuracy.

### Fitting reliability

- Single-start differential evolution was fine for the incumbents but missed
  the optimum of several 8–14-parameter theories by up to 421 NLL. `xsl_05`
  contains `xsl_04` as a special case, yet it had fitted 300 NLL worse.
  Multi-start, warm-started refits fixed most of this, and the loop now
  warm-starts every candidate.
- **Separate optima.** Better training fits need not generalise better. In
  one kachergis fold a refit moved to a different optimum: 41 NLL better on
  training, 109 worse held out. Held-out differences of about 100 can
  therefore reflect which optimum a fold lands in. Differences among the
  commitment-gated variants (up to about 40) are smaller than that.

### Leakage through pinned constants

`xsl_10`–`12` were presented as leaner versions of `xsl_09`. In fact they
declared six of its parameters as fixed numbers (`lam` 6, `Mmax` 30, `rho`
.15, `th` .79, `kc` 25, `xi` 1), which are exactly `xsl_09`'s full-corpus
fitted values, visible on the leaderboard. Because those values were fitted
on all 47 conditions, every CV fold inherited information from its own
held-out conditions, and the stated k understated the tuned parameters.

Refit with those six freed, `xsl_10` converges to exactly `xsl_09`. `xsl_12`
loses about 8 NLL of its gain but keeps a real 16-NLL improvement. The loop
now refits any constant that a candidate pins under a name a leaderboard
theory fits, and the prompt forbids hard-coding fitted values.

### Phase 2: debate between `xsl_12` and fazly

The two sides were `xsl_12`, the best generated theory, and fazly, the
incumbent closest to people's item accuracy and structurally different. Each
round runs three steps
([`main_xsl_debate.py`](../main_xsl_debate.py), [`src/xsl/debate.py`](../src/xsl/debate.py)):

1. **Queries.** Each side's advocate proposes a **corpus query**: a set of
   conditions plus a Python statistic of their per-item accuracies on which
   its theory should match people better. Predictions are population-mean
   accuracies under each theory's random-ability fit. A query counts only if
   the two predictions differ by at least 2 SE of the human value
   (bootstrapped over subjects). The theory closer to people wins it.
2. **Arbitration.** An arbiter reads both outcomes, the ledger of earlier
   queries and both theories' held-out NLL. It picks a theory to revise,
   either keeping its central claim (`new_model`) or replacing it
   (`new_theory`).
3. **Revision.** The generator revises that theory with up to 3 candidates,
   using the target itself as the bar. In rounds 1–3 a revision had to lower
   held-out NLL. In rounds 4–6 it had to pass the **query gate**: held-out NLL
   within 10 of the target's, *and* error on each query the target lost
   reduced by at least 1 SE.

Every query was separable on the first attempt, and each side won its own
query in every round. In all six rounds the arbiter revised the generated
theory (`new_model`), because fazly's held-out NLL is far worse.

| round | proposer | query | human ± SE | generated theory off by (SE) | fazly off by (SE) |
|---|---|---|---|---|---|
| 1 | `xsl_12` | drop from 1w×3o (222) to 1w×4o (221) | .201 ± .050 | −0.2 | −3.0 |
| 1 | fazly | mean of filt3E/6E/9E_9L | .589 ± .022 | −4.4 | +0.2 |
| 2 | `xsl_13` | mean of 216, 219 | .563 ± .043 | −0.2 | −2.5 |
| 2 | fazly | filt6E_6L, filt9E_6L, filt9E_9L, 2_x8_39_4x4, 3_x8_369_4x4 | .494 ± .021 | −3.4 | −0.1 |
| 3 | `xsl_13` | 207 (high ambiguity, near floor) | .103 ± .010 | +4.9 | +16.1 |
| 3 | fazly | late-repetition gain, filt\*_9L − filt\*_3L | .173 ± .026 | −5.1 | −1.1 |
| 4 | `xsl_14` | 225 minus 207 | .684 ± .055 | −3.7 | −6.9 |
| 4 | fazly | late-repetition gain at 6–9 early exposures | .177 ± .038 | −3.6 | −1.4 |
| 5 | `xsl_14` | 223 | .312 ± .029 | +0.9 | +4.2 |
| 5 | fazly | 2_x8_39_4x4, 3_x8_369_4x4, temp_cont_2olap2tr_contr, 218 | .409 ± .027 | −1.9 | +0.4 |
| 6 | `xsl_14` | 216 minus 223 | .267 ± .083 | −0.5 | −3.0 |
| 6 | fazly | filt6E_9L, filt9E_9L, 218, 2_x8_39_4x4, 3_x8_369_4x4 | .482 ± .023 | −3.1 | −0.1 |

Signed errors (prediction minus human) are for the generated theory in the
debate at the time: `xsl_12` in round 1, `xsl_13` in rounds 2–3, `xsl_14`
in rounds 4–6. Several statistics are differences between conditions.

The generated family wins on **load and ambiguity**: the cost of an extra
object per trial (fazly predicts a quarter of it), the 216/219 orderings,
and the floor in 207 (fazly is 16 SE too high). Fazly wins on **repetition**:
filtering designs and the mixed-frequency 4×4 conditions.

**Revisions.**

| round | gate | candidates | outcome |
|---|---|---|---|
| 1 | lower NLL | 1 | `xsl_13` accepted (16,905.5 → 16,886.6); its repetition gain `kpos` fits to .04 |
| 2 | lower NLL | 3 (16,889.9–16,898.9) | none beat `xsl_13` |
| 3 | lower NLL | 3 | `xsl_14` accepted (→ 16,880.2); `kpos` .20, `kappa` −0.90 |
| 4 | query | 3 (16,882.7–16,904.9) | none passed: lost-query error 3.6 → 3.6 SE for all three |
| 5 | query | 3 (16,886.0–16,911.5) | none passed: best query move 1.9 → 1.4 SE, at +31 NLL |
| 6 | query | 3 (16,889.7–16,914.7) | none passed: best query move 3.1 → 2.5 SE, at +34 NLL |

The accepted revisions improved the leaderboard score (−25 held-out NLL; wSSE
0.388 → 0.363; but see *Scoring checks*: with cold-started folds `xsl_12`
scores within 2 NLL of `xsl_14` on random folds and 22 better on grouped
folds) but barely moved the queries fazly won (−4.4 → −4.1 SE). In
round 4, every gated candidate predicted the same late-repetition gain as
`xsl_14` once fitted (.041–.043, against people's .177). The mechanisms
were in the code, and the fit switched them off. In rounds 5–6 the
candidates that moved fazly's queries most paid 31–34 held-out NLL for it,
including one that added a Fazly-style alignment channel. The candidates
that stayed within the NLL tolerance moved the queries by 0.2 SE or less.

**The filtering experiments.** These 12 conditions (338 people, 26% of all
test choices) cross early exposures (0, 3, 6, 9) with late exposures
(3, 6, 9). Mean accuracy:

| | human 3L / 6L / 9L | `xsl_14` 3L / 6L / 9L | fazly 3L / 6L / 9L |
|---|---|---|---|
| 0E | .37 / .49 / .59 | .50 / .55 / .58 | .51 / .63 / .69 |
| 3E | .45 / .48 / .58 | .46 / .48 / .51 | .47 / .57 / .62 |
| 6E | .42 / .55 / .59 | .45 / .47 / .50 | .46 / .54 / .59 |
| 9E | .41 / .51 / .60 | .45 / .47 / .50 | .45 / .53 / .57 |

People gain about .17 from 3 to 9 late exposures at every early level, and
early exposures cost nothing. **Both theories predict that early exposures
hurt**, in different ways. Fazly keeps the late gain but is too high with no
early exposure. `xsl_14` keeps the late gain only with no early exposure,
and is nearly flat (+.05) once there are any. The debate queries averaged
over early levels, so they saw only `xsl_14`'s problem.

**What the debate showed about the loop.**

- **Queries work.** Bootstrapped human SEs plus the 2-SE rule gave
  unambiguous, interpretable wins, and the advocates found them at once.
- **NLL-gated revision does not steer.** Fitting to the whole corpus is free
  to switch off the mechanism the debate asked for. The query gate makes the
  revision answer the query, and it shows the price: in this family, closing
  the repetition gap costs overall fit. Either the family's core (load-limited
  competitive encoding with commitment-gated exclusion) suppresses late
  gains after early exposure, or the corpus pulls in two directions. A model
  with both mechanisms would tell these apart.
- **The arbiter never chose fazly.** It always revised the side with better
  held-out NLL. A debate between theories closer in overall fit would test
  the arbiter more.

### Phase 3: prospective designs (`xsl_14` vs fazly)

The aim is a new experiment on which the two theories make clearly
different, pre-registrable predictions
([`main_xsl_design.py`](../main_xsl_design.py), [`src/xsl/design.py`](../src/xsl/design.py)).

1. **Proposal.** A designer (Sonnet 5.5) sees both theories, the corpus
   comparison and the debate ledger. It writes a design generator,
   `make_design(knobs, rng)`, with a few knobs, plus a pre-stated
   **contrast**: a statistic of per-item test accuracy.
2. **Validation.** Each design is checked against the runnable design space.
   Per arm: ≤ 36 words and objects, ≤ 108 trials, every word heard ≥ 2
   times, and ≤ 36-AFC tests with an explicit correct object that co-occurred
   with the word. There are at most 4 between-subject arms.
3. **Power search.** At every knob setting (3 random orders each),
   experiments with **50 people per arm** are simulated from each theory's
   random-ability fit. Each simulated experiment draws its parameters from
   the full fit or one of the five CV fold fits. The decision rule is
   pre-registered: the observed contrast favours whichever theory's
   prediction is on its side of the midpoint. Power is the smaller of the
   two rates of picking the theory that generated the data. The best setting
   is re-estimated with 2,000 fresh simulations per theory, so power is not
   inflated by selection.
4. **Acceptance.** At power ≥ .8 the design is frozen into the queue, hashed
   and timestamped, with every leaderboard theory's per-item predictions.
   Otherwise the designer sees the result and revises.

Four proposals produced three accepted designs. The rejected one was a
massed-vs-spaced repetition contrast: the two theories' predictions differed
by only .015, for power .70. Each search took 1–6 s.

| design | structure | contrast | `xsl_14` | fazly | power |
|---|---|---|---|---|---|
| **retroactive object reappearance** | 1 arm, 27 words × 27 objects, 63 trials. Block 1: 18 pairs in 2×2 trials, 4 times each. Block 2: 9 of the 18 old objects reappear as foils, 1 new word × 4 objects per trial, 27 trials. Test: the 18 old words, 18-AFC | control − foil-object pairs | +.156 | .000 | .993 |
| **synonym vs new label** | 1 arm, 27 words × 18 objects (w > o), 42 trials. Phase 1: 9 words learned 1×1. Phase 2 in 3×3 trials: 9 second labels for those objects and 9 labels for new objects, 4 times each. Test: the 18 phase-2 words, 18-AFC | new-object labels − second labels | +.186 | −.007 | .999 |
| **sparse vs dense, matched exposure** | 2 arms × 18 words × 18 objects, 6 exposures per word: 1 word × 2 objects (108 trials) vs 4×4 (27 trials) | sparse − dense mean accuracy | +.247 | +.043 | .964 |

**What every theory predicts.** The queue freezes all 19 leaderboard
theories' predictions, which shows what each design actually discriminates:

| contrast | predicts ≈ 0 | predicts a clear effect |
|---|---|---|
| retroactive reappearance | fazly, kachergis, uncfam_gamma, uncfam_attention, baseline (all .000); Bayesian_decay .02 | every interference theory: `xsl_03`–`14` +.13 to +.26, tilles +.33 |
| synonym vs new label | fazly −.01, `xsl_03`–`06` and `xsl_08` (≤ .03), Bayesian_decay, baseline; tilles +.06 | `xsl_09`–`14` +.11 to +.19, `xsl_07` +.15, kachergis and uncfam +.22 to +.28 |
| sparse vs dense | fazly .04, Bayesian_decay .06, baseline .08 | generated theories +.13 to +.28, kachergis and uncfam +.33 to +.34; tilles **−.20** |

- **Retroactive reappearance is the most valuable design.** It splits the
  field along one mechanism: whether learning a new word can erode an old
  word's link to the same object. Theories that update only the words heard
  on a trial predict exactly no effect, whatever their parameters. Every
  interference theory predicts a cost. The corpus has no condition that
  isolates this.
- **Synonym vs new label** is a mutual-exclusivity test with late-introduced
  second labels. It separates fazly (and the `xsl_04`–`06` subfamily) from
  `xsl_14` and the uncfam models. Published work on late-introduced and
  one-to-many mappings (including the sealed koehne2013 holdout) may already
  bear on it, so check before running it.
- **Sparse vs dense is largely answered already.** Its dense arm is close to
  corpus condition 223 (4×4, 27 trials, human .31; `xsl_14` predicts .34,
  fazly .43). Its sparse arm sits next to 222 (1 word × 3 objects, human
  .39). The search optimises discriminability, not novelty relative to the
  corpus, so a redundancy check is the obvious next filter.

#### Kachergis vs fazly

The same pipeline, run on the two best incumbents by held-out NLL. The
designer saw no debate ledger, since there was no debate for this pair.
All three proposals were accepted on their first attempt.

| design | structure | contrast | kachergis | fazly | power |
|---|---|---|---|---|---|
| **mutual exclusivity vs co-occurrence** | 1 arm, 18 words × 30 objects, 66 trials. Phase 1: 6 words learned 1×1, 3 times each. Phase 2: 1 word × 3 objects per trial, 4 times each. 6 "ME" words always appear with their novel target and 2 known objects; 6 control words with 3 novel objects. Test: 3-AFC over each word's trio | ME − control | +.476 | .000 | 1.000 |
| **hub vs private referent** | 1 arm, 12 words × 24 objects, 60 trials of 1 word × 3 objects, 5 per word; each word always appears with the same trio. Half the words' referents also appear in other words' trials (hubs); half are private, with hub companions. Test: 24-AFC | hub referent − private referent | −.143 | .000 | .978 |
| **trial order at matched counts** | 1 arm, 12 words × 24 objects, 72 trials, 1 word per trial. Each word has a referent R (on 5 of its 6 trials: 3 alone, 2 ambiguous) and a decoy D (on 3: 1 alone, 2 ambiguous), with the same counts in both groups. "Early" words see R alone first and D alone last; "late" words the reverse; 2 ambiguous [R, D] trials in between. Test: 24-AFC | late − early | +.165 | −.007 | .988 |

What every theory predicts:

| contrast | ≈ 0 | positive | negative |
|---|---|---|---|
| ME vs co-occurrence | fazly, baseline (.000); Bayesian_decay .04 | kachergis and uncfam +.47 to +.50, tilles +.35, `xsl_07` +.30, `xsl_09`–`14` +.18 to +.26, `xsl_03`–`06`, `xsl_08` +.09 to +.11 | |
| hub vs private | fazly, baseline (.000) | | every other theory: kachergis and uncfam −.14 to −.15, Bayesian_decay −.07, generated −.19 to −.36, tilles −.38 |
| trial order | fazly, baseline, Bayesian_decay, uncfam_gamma, tilles, `xsl_03`–`08` (all within ±.05) | kachergis +.17, uncfam_attention +.14 | `xsl_09`–`14` −.15 to −.23 |

- **One lever.** All three designs put a single word on each trial. Fazly
  normalises alignments only across the words on a trial, so with one word
  it reduces to co-occurrence counting. It predicts exactly the baseline's
  zero on any contrast that counting cannot see. This is a real mechanistic
  difference: fazly has no object-side competition. But the designer found
  one lever and used it three times, although the queue was in its prompt.
  The ME design's outcome is also close to foregone, given how robust mutual
  exclusivity is in people.
- **The rationale can be wrong while the design is fine.** For the hub
  design, the designer argued that kachergis's entropy-weighted attention
  would favour hub referents (+.4 to +.6). The computed prediction is the
  opposite (−.14): hub referents lose because other words also claim them.
  The design was accepted on the computed predictions, which the decision
  rule uses. The rationale shipped with a queued design must therefore be
  checked against those predictions before it is pre-registered.
- **The trial-order design is a three-way test.** The question is whether
  the first unambiguous exposure or the last one wins when counts are equal.
  Kachergis and uncfam_attention predict that late words are learned better
  (familiarity-weighted attention lets the decoy capture the ambiguous
  trials for early words). The commitment-gated family predicts the reverse
  (early commitment protects the referent). Fazly and the other counting-like
  models predict no difference. Of the six designs so far, it is the only
  one on which `xsl_14` and kachergis predict opposite signs.
- Cost ≈ $0.54 (3 LLM calls).

#### `xsl_14` vs kachergis

All three proposals were accepted on their first attempt.

| design | structure | contrast | `xsl_14` | kachergis | power |
|---|---|---|---|---|---|
| **ambiguity at fixed word frequency** | 2 arms × 18 words × 18 objects, 6 exposures per word: 1 word × 4 objects (108 trials) vs 3×3 (36 trials) | 1-word − 3-word arm | −.204 | +.147 | .999 |
| **massed vs spaced** | 1 arm, 18 × 18, 36 trials of 3×3, 6 exposures per word: 9 words in runs on consecutive trials, 9 spaced at least 2 trials apart | massed − spaced | +.040 | −.022 | .841 |
| **object load within an arm** | 1 arm, 24 × 24, 72 trials: 12 words always in 2×2 trials, 12 in 2 words × 6 objects, 6 exposures each; 12-AFC within each set | 2×2 − 2×6 words | +.479 | +.299 | .998 |

- **The corpus already largely answers two of these.** Arm A of the
  ambiguity design is in effect corpus condition 221 (1 × 4, 18 words, 108
  trials). People score .19 there, and kachergis already predicts .51.
  Arm B matches 224 (3×3, 36 trials, people .43). The corpus therefore
  implies a contrast of about −.24: close to `xsl_14`'s −.20, and far from
  kachergis's +.15. The load design's between-condition counterpart (2×2 in
  225 vs 2×4 in 205, both 54 trials) shows a drop of .48. This favours
  `xsl_14`'s larger load cost (it predicts .28 for that pair, kachergis
  .10). The within-arm version is a cleaner test of the same claim, but not
  a new question. Single-word conditions do vary a lot in the corpus,
  though: 215 and 222 share their layout but score .74 and .39.
- **Massed vs spaced is marginal.** All 19 theories predict between −.02
  and +.05. Power is .84 only because within-arm contrasts are precise, and
  a small shift in the human value would leave the decision unclear.
- The designer cited kachergis's *predictions* for corpus conditions (e.g.
  "1x4: 0.51") as if they were evidence, without checking them against the
  human column it was shown. This is another reason for an automatic
  redundancy check.
- Cost ≈ $0.31 (3 LLM calls).

#### Across the three pairs

The nine queued designs, with each theory's predicted contrast. SD is the
simulated SD of the contrast at N = 50 per arm, under the design's first
theory. "Separates" lists the theories whose predictions differ by at least
3 SD, which corresponds to power ≈ .93 under the midpoint rule.

| design (pair it was built for) | `xsl_14` | kachergis | fazly | SD | separates |
|---|---|---|---|---|---|
| trial order at matched counts (K–F) | −.181 | +.165 | −.007 | .036 | **all three** |
| ME vs co-occurrence (K–F) | +.256 | +.476 | .000 | .040 | **all three** |
| retroactive reappearance (X–F) | +.156 | .000 | .000 | .030 | X from K, F |
| ambiguity at fixed frequency (X–K) | −.204 | +.147 | −.168 | .053 | K from X, F |
| object load within arm (X–K) | +.479 | +.299 | +.332 | .033 | X from K, F |
| synonym vs new label (X–F) | +.186 | +.264 | −.007 | .030 | F from X, K |
| sparse vs dense (X–F) | +.247 | +.331 | +.043 | .057 | F from X, K |
| hub vs private referent (K–F) | −.227 | −.143 | .000 | .034 | F from X, K |
| massed vs spaced (X–K) | +.040 | −.022 | +.012 | .029 | none at 3 SD |

Designs built for one pair often separate a third theory too. The trial-order
and ME designs each settle all three pairwise questions in one experiment.
Together with retroactive reappearance, the only design that isolates
`xsl_14`'s interference mechanism from both incumbents, they are the
strongest candidates for a first human run.

**Caveats (all runs).**
- Power assumes one of the two theories generated the data. In the filtering
  conditions people matched neither, so the pre-registration should add a
  third outcome: the human value outside both theories' predictive intervals.
- Several designs use structures absent from the corpus: 1×1 trials, more
  words than objects, and block structure. There the predictions extrapolate
  the fitted parameters.
- Within-arm item contrasts get high power from 50 people. Test order and
  item counterbalancing beyond random assignment are not modelled.
- The designer's mechanistic rationales are LLM claims. The predictions are
  computed, and the all-theories table is the check on them; for the
  retroactive design, for instance, fazly's prediction of exactly zero
  confirms its stated reason.
- Cost ≈ $0.37 (4 LLM calls, 40k input and 29k output tokens).

### Theory comparison (2026-12-03)

[`scripts/xsl/compare_theories.py`](../scripts/xsl/compare_theories.py)
applies the repo's theory-comparison measures (`compare_models.py`,
`compare_experiments.py`, `explore_revise.py`) to the 19 leaderboard
theories, with the corrected tilles, plus `xsl_01` and `xsl_02` refitted under
random ability ([`results/xsl/subject_xsl_01_02/`](../results/xsl/subject_xsl_01_02/);
cold grouped CV only). The experiments are the 47 corpus
conditions and the 9 queued designs. Predictions are population-mean
accuracies at each full fit; distances are RMS differences in accuracy, each
condition or design weighted equally. Full tables:
[`results/xsl/compare_theories/note.md`](../results/xsl/compare_theories/note.md).

- **Rank tracks size, not flexibility.** Among generated theories, held-out
  NLL improves with declared parameters (Spearman −.80) and code length
  (−.86). Prior-predictive spread (60 uniform draws from the bounds) does
  not track rank (−.03): from `xsl_04` on it is .22–.28 for nearly every
  generated theory. The later theories fit better within about the same
  range of behaviour. Every declared parameter is used. Over all 21 theories,
  now all scored cold grouped at the robust budget, parameter count still
  tracks rank (−.94; −.89 among generated) and code length less so (−.57;
  −.74): `xsl_01`, the shortest theory (4
  parameters, 146 tokens), is 79 NLL ahead of kachergis (36 ahead of
  uncfam_gamma, the best incumbent cold grouped). `xsl_02` is 185
  behind kachergis and level with fazly, so not every generated theory
  beats every incumbent. `xsl_01` is also the only theory that keeps a
  guessing rate above its floor (.019).
- **The top cluster behaves as one theory.** `xsl_09` and `xsl_11`–`14` are at
  most .018 apart on the corpus and .034 on the designs. For scale,
  kachergis vs fazly is .099 / .149 and `xsl_14` vs kachergis .084 / .131.
  `xsl_10` is `xsl_09` (.0001), and kachergis and uncfam_attention are .005
  apart. The lineage starts between fazly and the kachergis group (`xsl_01`,
  `xsl_03`, which are .029 apart) and moves to a region of its own.
  `xsl_02` sits off to the side, nearest fazly.
- **Code similarity predicts behaviour.** Distances between `learn` sources
  (normalised compression distance) correlate .71 with corpus distances and
  .77 with design distances (Mantel, 21 theories). The designs order the
  theories almost as the corpus does (.89); they separate the same pairs,
  more strongly.
- **Which experiments separate theories.** The designs separate theories more
  than a typical corpus condition (median .082 vs .067), but the most
  separating experiments are mostly corpus conditions (215, 211, 222, with
  retroactive reappearance and ME among them). Among generated theories,
  order-matched counts and retroactive reappearance are 1st and 5th of 56
  experiments. The ambiguity and object-load designs (built for `xsl_14` vs
  kachergis) are 38th and 43rd: they would not separate the top cluster.
- **Revisions.** Each theory's parent is the one the generator was told to
  build on, or the debate's target (14 steps from kachergis). The first
  three were full rewrites (code distance .69–.75, behaviour .085–.122);
  `xsl_01` gained 79 held-out NLL on kachergis while moving slightly away
  from people's condition means. `xsl_03` gained 355 on `xsl_02` (cold
  grouped), the largest held-out gain of any step, and is the best of all
  scored theories on the freq369 family. After those, `xsl_04` and `xsl_09` made
  nearly all the progress toward people's condition means (RMS −.009 and
  −.014), but cold grouped only `xsl_09` gained held out (−38); `xsl_04`
  gained 59 on the stored warm folds and nothing here (+5), and
  `xsl_03`–`08` are within 21 of each other. No other later step gained more
  than .0034 in RMS, and four moved away. At most 31% of any step's behavioural change went toward the data.
  The debate revisions changed the code a lot (compression distance .19,
  .22; about 80 tokens each) and the predictions little (.012, .007), and both
  lost under cold-grouped CV (+15, +7 NLL).

### Lesion study of `xsl_09` (2026-12-04)

[`scripts/xsl/lesion.py`](../scripts/xsl/lesion.py) asks which of
`xsl_09`'s 15 fitted parameters and six mechanisms earn their place. Each
variant pins parameters to fixed values in its own parameter block, so the
learner code is unchanged, and is scored like the generated theories in
`cv_checks_robust`: cold-started fits on the 5 experiment-grouped folds at
popsize 12, maxiter 60, 2 restarts. Refit noise there is about 5 in total
(`xsl_09` vs `xsl_10`). Full tables:
[`results/xsl/lesion_xsl_09/note.md`](../results/xsl/lesion_xsl_09/note.md).

| variant | removed | k | held-out NLL | vs lean |
|---|---|---|---|---|
| `xsl_09` | (reference) | 15 | 17,002.5 | +37.0 |
| `xsl_08` | (its parent: no commitment) | 13 | 17,040.5 | +74.9 |
| `xsl_03` | (reference) | 7 | 17,043.8 | +78.3 |
| pin | `xi` = 1, `lam` = 6 (both at a bound on nearly every fold) | 13 | 17,007.3 | +41.7 |
| lean | pin, no saturation (`Mmax`), no object-count decay scaling (`p`) | 11 | 16,965.5 | 0 |
| lean − exclusion | `xi` = 0 | 11 | 16,960.1 | −5.4 |
| lean − test competition | `b` = 0 | 10 | 16,971.9 | +6.4 |
| lean − contiguity | `r` = `rho` = 0 | 9 | 16,983.5 | +18.0 |
| core | `xi` = `b` = 0 | 10 | 17,002.7 | +37.2 |
| lean − boost (`lam` free) | `kc` = 0 | 11 | 17,040.8 | +75.2 |
| lean − commitment (`lam` free) | `kc` = `xi` = 0 | 10 | 17,023.5 | +58.0 |

- **Four parameters go without loss.** `xi` and `lam` sit at their bounds,
  and pinning them costs nothing (+4.7). Removing `Mmax` and `p` as well
  gains 37: 33 worse on the held-out filtering family, 68 better on freq369,
  so these two parameters fit filtering and extrapolate badly.
- **The commitment boost carries the theory.** Once a word's dominant
  object holds most of its association, the boost strengthens that pair on
  every exposure. Removing it costs 75; removing all commitment costs 58.
  With the boost in place, claim exclusion and its redistributed credit add
  nothing (−5). The step from `xsl_08` added threshold, boost and exclusion
  together, and `xsl_09`'s name and rationale credit the part that does not
  matter.
- **One form of competition between words for objects is needed.** Removing
  claim exclusion or test-time competition alone costs at most 6; removing
  both costs 37.
- **Identifiability improves but is not solved.** `p` and `Mmax`, the
  parameters that moved most between refits, are gone. But `kc` still
  reaches 40 on some fold and `th` reaches .9 in core and lean − exclusion:
  a very strong boost for very dominant pairs, whose size and threshold
  trade off.
- **Selection.** The pins were chosen from fits on these folds, and lean
  and lean − exclusion are the best of 12 variants scored on them, so their
  margins over `xsl_09` are optimistic. The no-commitment lesion was also run
  with `lam` pinned at 6. That cost 150, not 58: the pin is justified only
  while commitment is on.
- **Second seed.** Lean and lean − exclusion, with `xsl_09`, `xsl_12`,
  `xsl_03` and uncfam_gamma, refit on fold seed 1 with optimiser seed 1000
  ([`results/xsl/lesion_xsl_09_seed1/note.md`](../results/xsl/lesion_xsl_09_seed1/note.md)):
  16,954.9 and 16,965.4, against 16,987.1 (`xsl_09`), 16,987.5 (`xsl_12`),
  17,036.4 (`xsl_03`) and 17,168.8 (uncfam_gamma). The order holds and the
  gain over `xsl_09` shrinks to 22–32, again from freq369 (−59) against
  filtering (+39). `xsl_09` and `xsl_12` moved 15 and 9 between seeds, the
  reduced theories 0.1 and 5. This is a refit replicate more than a new
  split: grouped folds are filled largest family first, so filtering,
  freq369 and temporal contiguity keep their folds on every seed and only
  13 single-condition experiments moved.

## Caveats

- **One lineage, one LLM.** Every leading theory refines `xsl_01`, and only
  Sonnet 5.5 has been used. The structure of the debate's failure suggests
  the lineage has hit a limit, not that the problem is unsolvable.
- **Over-parameterisation.** The commitment-gated family has parameters at
  their bounds (see the leaderboard). Its predictions are validated; its
  parameter values are not. The lesion study removes four of `xsl_09`'s
  parameters without loss, but `kc` and `th` still reach their bounds.
- **Adaptive overfitting of the CV split.** The generator saw per-condition
  held-out results on a fixed split every round, so the split itself may be
  overfit. The sealed holdouts are the guard and have not been used.
- **Unpenalised degrees of freedom.** Learners carry hard-coded constants
  the LLM chose after seeing the data (about a dozen in `xsl_14`). Constants that copy fitted values are
  now refitted, but other choices are not counted in k.
- **Cross-validation.** Leaderboard folds are warm-started from the
  full-corpus fit and split near-replicate conditions across folds. The
  checks above measure the effect for seven theories; the other 12 have not
  been rerun, and the leaderboard still shows warm-started scores.
- **Debate queries were chosen with the human data visible**, so each side
  winning its own query is close to guaranteed, and the 2-SE test ignores
  uncertainty in the predictions.
- **Fit instability.** Separate optima make differences of about 100 NLL
  fragile. Three incumbents and the baseline (‡) have standard, not robust,
  fits under random ability.
- **Incumbent panel.** Hypothesis-testing models are absent, and the
  debate's opponent was a three-parameter model.
- **Index exploitation ruled out.** Every theory gives identical NLL with
  indices shuffled, and the loop shuffles by construction.

## Cost

LLM cost from logged tokens at OpenRouter list price for Sonnet 5.5 ($2 / $10
per million input / output tokens):

| stage | LLM cost |
|---|---|
| generation rounds 1–9 | ≈ $3.8 (≈ $1.30 of it one runaway reply, now capped) |
| generation rounds 10–12 | ≈ $0.85 |
| debate rounds 1–3 | ≈ $1.04 |
| gated debate rounds 4–6 | ≈ $1.48 |
| Phase 3 designs (10 proposals) | ≈ $1.22 |
| re-scores, robust refits, sensitivity checks | none (local fitting) |
| **total** | **≈ $8.4** |

Compute dominates wall time: each debate round took about 4 h, almost all
of it fitting and cross-validating candidates. Early in the project the
OpenRouter key reported $32.39 spent, about $28 more than the logged tokens
explain. No hidden retries appear in the run logs; OpenRouter's Activity
page would settle it. The key ran out of credits once, after debate round 4;
the run resumed from its saved state.

## Next steps

0. **Finish moving to cold-started, grouped CV.** It is now the default
   accept gate (`04f3fa80`), but the stored leaderboard is still
   warm-started: the next run of the loop or the debate re-scores all 19
   theories first (several hours). Still to do: add fold seeds or repeated
   grouped splits, and report bootstrap intervals on NLL differences, so
   that a revision has to beat noise of about 20–30 NLL.
0b. **Done: the tilles port follows the corrected XSLmodels `tilles()`**
   (`20826a50`, `e5fd145b`). XSLmodels after the `e70c10c` pin corrects
   eq 1's 1/C, eq 2's denominator, eq 7's entropy normalisation (alpha
   updated for every seen word) and flux on zero denominators. The port
   matches R `b44b9fa` to ~1e-14; `incumbents.json` holds xsl-bakeoff's refit
   (SSE .6061, was .6125), and the R bridge runs tilles in that build.
   Refit under random ability and scored cold-grouped, the correction gains
   21 NLL on the full corpus and 25 held out (17,488.3 → 17,463.1); tilles
   stays last of the scored incumbents, 44 behind fazly
   ([`results/xsl/tilles_corrected/note.md`](../results/xsl/tilles_corrected/note.md)).
   Phase 3's frozen tilles predictions are still from the old model. No
   other ported model, the scoring code, or the corpus changed.
1. **A structurally different theory for repetition.** The gated debate
   shows that patching the commitment-gated family does not produce "late
   repetitions help, early exposures don't hurt". Seed generation from fazly,
   adding load-dependent encoding, or ask for a hybrid with both mechanisms to
   measure the trade-off directly.
2. **Phase 3, next.**
   - Add a corpus-redundancy check: reject designs whose contrast the
     existing conditions already pin down. Two of the three `xsl_14` vs
     kachergis designs, and the sparse-vs-dense design, would fail it.
   - Add a "neither theory" outcome to the decision rule.
   - Export the trial-order, ME and retroactive-reappearance designs for a
     human run.
   - Push the designer toward diversity: queued designs are in its prompt,
     but it reused the one-word-per-trial lever three times.
   - Target the open filtering interaction (early × late exposure), where
     both theories are wrong.
3. **Reparameterise the commitment-gated family.** The lesion study
   (`xsl_09`) shows it can lose `xi`, `lam`, `Mmax` and `p`, and keep one of
   claim exclusion or test-time competition; the reduced theory keeps its
   lead on a second fold and optimiser seed. Still open: which of `Mmax` and
   `p` causes the freq369 extrapolation failure, the `kc`/`th` trade-off (and
   the hard-coded `steep`), and an independent test of the freq369 gain
   (new data: no fold seed changes that family's training set). Also fix `lapse` at 0 under random ability: one fewer
   parameter for every theory.
4. **Robustly refit** the theories that only have standard fits (‡).
5. **Evaluate once on the sealed holdouts**, reporting adults and children
   separately.
6. Try a second generator LLM, and a debate between two closer theories
   (e.g. `xsl_14` vs `xsl_04`).
7. Mode A, sequential unsealing.

## Appendix A: binomial-objective results

Item-count binomial with a freely fitted guessing rate (robust fits unless
marked), and the same with the guessing rate capped at .10. NLLs are on a
different scale from the random-ability tables.

| rank | theory | k | held-out NLL | held-out wSSE | lapse | held-out NLL, lapse ≤ .10 | fit |
|---|---|---|---|---|---|---|---|
| 1 | `xsl_09` | 14 | **3,192.8** | **0.400** | .23 | **3,288.5** | robust |
| 2 | fazly | 3 | 3,504.5 | 0.492 | .15 | 3,486.8 | robust |
| 3 | `xsl_08` | 12 | 3,519.2 | 0.486 | .20 | 3,392.6 | robust |
| 4 | `xsl_07` | 10 | 3,534.1 | 0.494 | .20 | 3,396.3 | robust |
| 5 | `xsl_03` | 6 | 3,551.4 | 0.499 | .31 | 3,571.8 | robust |
| 6 | `xsl_05` | 9 | 3,566.9 | 0.501 | .29 | — | robust |
| 7 | uncfam_gamma | 5 | 3,593.4 | 0.505 | .23 | 3,685.0 | robust |
| 8 | `xsl_04` | 8 | 3,607.0 | 0.514 | .29 | — | robust |
| 9 | `xsl_02` | 6 | 3,652.4 | 0.536 | .23 | — | single-start |
| 10 | `xsl_01` | 5 | 3,652.6 | 0.526 | .34 | — | single-start |
| 11 | `xsl_06` | 10 | 3,678.1 | 0.517 | .31 | — | robust (lower bound) |
| 12 | kachergis | 4 | 3,916.8 | 0.604 | .28 | 4,018.1 | robust |
| 13 | tilles | 4 | 3,931.8 | 0.600 | .30 | — | single-start |
| 14 | uncfam_attention | 4 | 3,987.2 | 0.622 | .29 | — | single-start |
| 15 | Bayesian_decay | 4 | 4,037.8 | 0.647 | .38 | — | single-start |
| 16 | co-occurrence baseline | 1 | 6,716.9 | 1.353 | .28 | — | single-start |

**The guessing cap changes conclusions under the binomial.** Fazly, `xsl_07`
and `xsl_08` fit well with little guessing, and they predict held-out
conditions *better* with the cap. uncfam_gamma, kachergis and `xsl_03` lean
on guessing, compensate in other ways when capped, and predict worse.
`xsl_09` also does worse (+96) but stays first. The ranking between fazly
and `xsl_07`/`08` flips with the cap. The random-ability likelihood resolved
this.

**Where `xsl_09` beat fazly** (binomial, held-out NLL difference; negative
means `xsl_09` is better): −311.7 in total, winning 33 of 47 conditions. The
largest gains were 215 (1×3, −97.5), 206, 220, 223, 216 and 201. The losses
were concentrated in short filtering designs (filt0E_3L +42.6), 301
(+38.3) and the frequency-manipulated 4×4 conditions (+20–22). This is the
same repetition weakness the debate later isolated.

## Appendix B: generation trajectory, rounds 1–9

Multinomial objective on the `2999e8b` export (not comparable with the
tables above).

| round | accept gate | theory | held-out NLL (multinomial) | Δ vs previous best | LLM cost |
|---|---|---|---|---|---|
| 1 | BIC | `xsl_01` | 16,146.9 | −127.9 (vs kachergis) | $0.24 |
| 2 | BIC | `xsl_02` | 16,104.9 | −42.0 | $0.28 |
| 3 | BIC | `xsl_03` | 16,128.6 | +23.7 | $0.30 |
| 4 | BIC | `xsl_04` | 15,879.4 | −225.5 | $0.30 |
| 5 | BIC | `xsl_05` | 16,040.9 | +161.5 | $1.57 † |
| 6 | BIC | `xsl_06` | 16,095.6 | +216.2 | $0.29 |
| 7 | CV | `xsl_07` | 15,529.5 | −349.9 | $0.25 |
| 8 | CV | `xsl_08` | 15,496.1 | −33.4 | $0.27 |
| 9 | CV | `xsl_09` | 15,417.3 | −78.8 | $0.30 |

† Includes one runaway reply: 128k output tokens of invented tool-call
markup.

Under BIC, rounds 5 and 6 produced theories with better BIC than `xsl_04`
but worse held-out NLL. The group likelihood treats all 31k choices as
independent, so the log(N) penalty per parameter is small next to the NLL
differences at stake. Part of their poor held-out scores was also
single-start fitting.

Rounds 10–12 under random ability (as generated → honest, after freeing
pinned values): `xsl_10` 16,913.8 → 16,922.0; `xsl_11` 16,914.5 → 16,913.6;
`xsl_12` 16,897.6 → 16,905.5. A labelling bug in the first attempt (a second
`xsl_08`) was caught after one round. Labels now continue from the highest
number, and duplicate labels cannot be saved.

## Reproducing

```bash
# generation (multinomial objective, as run): seeds + 9 rounds, resumable
uv run python main_xsl_offline.py --objective multinomial --llm_provider openrouter \
    --llm_model anthropic/claude-sonnet-5.5 --n_rounds 9 --max_iters 3 --out results/xsl/mode_b

# re-score every theory + incumbents under the binomial objective
uv run python main_xsl_offline.py --n_rounds 0 --incumbents \
    --import_from results/xsl/mode_b/leaderboard.json --out results/xsl/binomial_e70c10c

# robust multi-start refits, then the lapse <= .10 sensitivity check
uv run python scripts/xsl/robust_refit.py --source results/xsl/binomial_e70c10c \
    --out results/xsl/binomial_e70c10c_robust --labels inc_fazly inc_uncfam_gamma kachergis \
    xsl_03 xsl_07 xsl_08 xsl_09 xsl_04 xsl_05 xsl_06 \
    --bounds "xsl_09:s=[0.01, 4]" "xsl_09:kc=[0, 40]"
uv run python scripts/xsl/robust_refit.py --source results/xsl/binomial_e70c10c_robust \
    --out results/xsl/binomial_e70c10c_lapse10 --lapse_max 0.1 --restarts 2 \
    --labels inc_fazly inc_uncfam_gamma kachergis xsl_03 xsl_07 xsl_08 xsl_09

# per-subject responses (XSLmodels checkout at the manifest commit), then the
# random-ability refits, warm-started from the binomial robust fits
Rscript scripts/xsl/export_subject_responses.R --xslmodels ../XSLmodels
uv run python scripts/xsl/robust_refit.py --source results/xsl/binomial_e70c10c_robust \
    --source_objective binomial --objective subject --out results/xsl/subject_e70c10c_robust \
    --labels inc_fazly inc_uncfam_gamma kachergis xsl_03 xsl_07 xsl_08 xsl_09 xsl_04 xsl_05 xsl_06

# generation under the random-ability objective (the default), seeded with those
# fits plus the remaining incumbents
cp results/xsl/subject_e70c10c_robust/leaderboard.json results/xsl/mode_b_subject/
uv run python main_xsl_offline.py --n_rounds 0 --incumbents --out results/xsl/mode_b_subject
uv run python main_xsl_offline.py --llm_provider openrouter --llm_model anthropic/claude-sonnet-5.5 \
    --n_rounds 3 --max_iters 3 --out results/xsl/mode_b_subject

# Phase 2 debate, from the honest leaderboard (resumable; --rounds adds rounds)
uv run python main_xsl_debate.py --a xsl_12 --b inc_fazly --rounds 3 \
    --llm_provider openrouter --llm_model anthropic/claude-sonnet-5.5

# gated continuation: copy that run's state, then 3 more rounds
cp -R results/xsl/debate_xsl_12_vs_inc_fazly results/xsl/debate_xsl_12_vs_inc_fazly_gated
uv run python main_xsl_debate.py --a xsl_12 --b inc_fazly --gate nll_and_query --rounds 3 \
    --out results/xsl/debate_xsl_12_vs_inc_fazly_gated \
    --llm_provider openrouter --llm_model anthropic/claude-sonnet-5.5
```

```bash
# scoring checks: wSSE recomputation, cold-start and grouped CV (resumable; report rewrites comparison.md)
.venv/bin/python scripts/xsl/cv_checks.py run --workers 12
.venv/bin/python scripts/xsl/cv_checks.py report
.venv/bin/python scripts/xsl/cv_checks.py run --out results/xsl/cv_checks_robust \
    --labels xsl_14 xsl_13 xsl_12 xsl_11 xsl_09 --popsize 12 --maxiter 60 --restarts 2 --workers 13
.venv/bin/python scripts/xsl/cv_checks.py run --out results/xsl/cv_checks_robust \
    --labels xsl_03 xsl_04 xsl_05 xsl_06 xsl_07 xsl_08 xsl_10 --splits grouped \
    --popsize 12 --maxiter 60 --restarts 2 --workers 12
.venv/bin/python scripts/xsl/cv_checks.py run --out results/xsl/cv_checks_robust \
    --labels kachergis inc_fazly inc_uncfam_gamma inc_bayesian_decay inc_uncfam_attention baseline \
    --splits grouped --popsize 12 --maxiter 60 --restarts 2 --workers 6
.venv/bin/python scripts/xsl/cv_checks.py report --out results/xsl/cv_checks_robust \
    --labels xsl_14 xsl_13 xsl_12 xsl_11 xsl_10 xsl_09 xsl_08 xsl_07 xsl_06 xsl_05 xsl_04 xsl_03 \
    kachergis inc_uncfam_gamma inc_uncfam_attention inc_fazly inc_bayesian_decay baseline
```

```bash
# xsl_01/02 under random ability (cold-grouped CV, the default), then the theory comparison
.venv/bin/python scripts/xsl/robust_refit.py --source results/xsl/binomial_e70c10c \
    --source_objective binomial --objective subject --out results/xsl/subject_xsl_01_02 \
    --labels xsl_01 xsl_02 --workers 12
.venv/bin/python scripts/xsl/compare_theories.py --workers 12
```

```bash
# lesion study of xsl_09: variants with parameters pinned, cold-grouped CV (resumable)
.venv/bin/python scripts/xsl/lesion.py run --workers 12
.venv/bin/python scripts/xsl/lesion.py report
# replicate on fold seed 1 / optimiser seed 1000, references refit alongside
.venv/bin/python scripts/xsl/lesion.py run --out results/xsl/lesion_xsl_09_seed1 \
    --seed 1 --fit_seed 1000 --variants lean lean-excl \
    --fit_refs xsl_09 xsl_12 xsl_03 inc_uncfam_gamma --workers 12
.venv/bin/python scripts/xsl/lesion.py report --out results/xsl/lesion_xsl_09_seed1 \
    --seed 1 --fit_seed 1000 --refs xsl_09 xsl_12 xsl_03 inc_uncfam_gamma
```

```bash
# Phase 3 prospective designs (resumable; --n_designs adds design slots)
uv run python main_xsl_design.py --a xsl_14 --b inc_fazly --n_designs 3 --max_iters 4 \
    --llm_provider openrouter --llm_model anthropic/claude-sonnet-5.5
uv run python main_xsl_design.py --a kachergis --b inc_fazly --debate results/xsl/designs_kachergis_vs_inc_fazly \
    --n_designs 3 --max_iters 4 --llm_provider openrouter --llm_model anthropic/claude-sonnet-5.5
uv run python main_xsl_design.py --a xsl_14 --b kachergis --debate results/xsl/designs_xsl_14_vs_kachergis \
    --n_designs 3 --max_iters 4 --llm_provider openrouter --llm_model anthropic/claude-sonnet-5.5
```

Every LLM exchange is logged under `results/xsl/<run>/round_NN/prompts/`
(debate revisions under `round_NN/revision/prompts/`), and each theory's
code is in `results/xsl/<run>/theories/<label>.yaml`.

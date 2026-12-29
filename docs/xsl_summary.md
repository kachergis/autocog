# Offline AutoCog for cross-situational word learning: summary

*2026-10-20; revised 2026-11-16 and 2026-11-19 after scoring checks, 2026-12-03 with theory-comparison metrics, and 2026-12-04 with a lesion study of `xsl_09`; 2026-12-07 headline numbers moved to the cold grouped score. Summary figure: [`figures/xsl_summary_figure.png`](figures/xsl_summary_figure.png); paper outline: [`xsl_paper_outline.md`](xsl_paper_outline.md). Full report: [`xsl_mode_b_report.md`](xsl_mode_b_report.md); design:
[`xsl_offline_proposal.md`](xsl_offline_proposal.md); branch `xsl-offline-phase0`.*

## What was done

We built a variant of AutoCog that collects no new data. An LLM (Claude
Sonnet 5.5) proposes theories of cross-situational word learning as prose
plus a `learn()` function. Each theory is fitted to the XSLmodels corpus and
compared with the xsl-bakeoff models. The project then debates the theories
and designs new experiments to tell them apart.

- **Data bridge (Phase 0).**
  - Exported 47 adult conditions from XSLmodels: 1,609 people and 31,266
    test choices, including per-person responses.
  - Ported the v05 incumbents (fazly, kachergis, uncfam_gamma,
    uncfam_attention, tilles, Bayesian_decay) to NumPy. The ports match R to
    within 2e-13.
  - Sealed the holdout sets; they have not been used.
- **Theory generation (Phase 1).**
  - 12 rounds of propose → fit → critique produced 12 theories (`xsl_01`–`12`).
  - Every theory is scored by 5-fold cross-validated held-out NLL over
    conditions.
  - Along the way:
    - the accept gate moved from BIC to cross-validation;
    - fitting became multi-start and warm-started;
    - the objective moved from multinomial, to binomial item accuracy, to a
      per-subject random-ability likelihood (logit-normal person offsets);
    - the loop now refits parameters the LLM had hard-coded at fitted values.
- **Debate (Phase 2).** Six rounds pitted the best generated theory against
  fazly, the incumbent closest to people's item accuracy.
  - Each side proposed a corpus query: a statistic on which it expects to
    match people better. A query counts only if the predictions differ by at
    least 2 bootstrapped standard errors.
  - An arbiter chose which theory to revise. Revisions became `xsl_13` and
    `xsl_14`.
  - The last three rounds used a stricter gate: a revision had to close the
    query its theory lost.
- **Prospective designs (Phase 3).** For each pair of xsl_14, kachergis and
  fazly:
  - the LLM wrote design generators with a pre-stated contrast;
  - a search simulated experiments with 50 people per arm from each fitted
    theory (with parameter uncertainty);
  - designs with power ≥ .8 were frozen into a hashed queue, with all 19
    theories' predictions.

LLM cost was about $8.4 in logged tokens. Everything else ran locally.

## Overall results

1. **Generated theories out-predict every incumbent.**
   - Scored the strict way (cold-started fits, whole experiments held
     out), the generated top cluster `xsl_09`–`14` reaches held-out NLL
     16,978–17,008. The best incumbent, uncfam_gamma, reaches 17,171;
     kachergis 17,214 and fazly 17,420. (On the original leaderboard, with
     warm-started random folds, `xsl_14` led with 16,880.2 against 17,135.1
     for kachergis; those numbers are optimistic.)
   - Held-out weighted SSE on the same score: `xsl_14` .417, against .562
     (fazly), .575 (kachergis) and .615 (uncfam_gamma).
   - All 12 generated theories refitted first under the final objective
     (`xsl_03`–`14`) rank above all six incumbents. Of the first two,
     refitted later, `xsl_01` beats kachergis (by 79 held-out NLL) but
     `xsl_02`, a propose-but-verify detour, trails it by 185.
     `xsl_03`, which undid that detour, is 170 ahead of kachergis.
   - **Cold grouped, the best incumbent is uncfam_gamma** (17,171.0), 43
     ahead of kachergis, once every incumbent was scored at the same budget.
     `xsl_01` still beats it, by 36; `xsl_03` by 127; `xsl_09`–`14` by
     163–193. It matches the top cluster on held-out filtering and loses
     on the single-condition experiments.
   - **Only three steps hold up held out.** Under cold grouped CV,
     kachergis 17,214 → `xsl_01` 17,135 → `xsl_03`–`08` 17,040–17,062 (tied)
     → `xsl_09`–`14` 16,978–17,008 (tied). Test-time competition
     (`xsl_04`), which looked like a 59-point gain on warm folds, gains
     nothing. Exposure scaling (`xsl_12`, −29) is borderline. Refitting the
     same theory twice (`xsl_09` and `xsl_10`) gives scores 5 apart.
   - **This lead survived three scoring checks**: cold-started folds, folds
     that hold out whole experiments, and a bootstrap over conditions (95%
     interval −381 to −139 against kachergis). In every variant `xsl_14`
     stays at least 205 NLL ahead of kachergis and fazly, and 170 ahead of
     the best incumbent, uncfam_gamma.
   - **The order at the top did not survive.** Refitted from cold starts at
     a larger budget, `xsl_09`–`14` fall within 25–30 NLL of each other, and
     the leader changes with the split (`xsl_13` on random folds, `xsl_12`
     when whole experiments are held out). `xsl_14`'s leaderboard lead came
     mostly from warm-started folds. They are a tied cluster, so the later
     steps (exposure scaling, the debate revisions) are not established
     improvements. Their predictions confirm it: `xsl_09`–`14` differ by at
     most .018 in predicted accuracy on the corpus, against .099 between
     kachergis and fazly.
   - They form one lineage built on `xsl_01` (`xsl_02` was a side branch): mutual-responsibility credit,
     interference instead of global decay, test-time competition for
     objects, contiguity, commitment with redistributed credit (`xsl_09`, the
     decisive later step), and exposure scaling.
   - **A lesion study shrinks `xsl_09` from 15 to 11 parameters without
     loss** (held-out 16,965.5 vs 17,002.5; the gain was selected on the same
     folds, so it is optimistic). Its bound-hitting `xi` and `lam`, and its
     unstable saturation and object-count decay terms, can go. What carries
     the theory is a commitment boost: once a word's dominant object holds
     most of its association, that pair is strengthened further on each
     exposure (removing it costs 75). Claim exclusion with redistributed
     credit, the idea `xsl_09` is named for, adds nothing once the boost is
     there: removing it from the reduced theory improves the score slightly
     (by 5 and 10 on the two seeds). One form of competition between words
     for objects is needed, either exclusion or test-time competition. So the best-supported
     account is interference-limited learning (`xsl_01`/`03`) plus
     contiguity, a commitment boost and one competition mechanism, with
     10–11 parameters. The boost's size and threshold still trade off at
     their bounds. On a second fold and optimiser seed the reduced theory
     stays ahead of `xsl_09` and `xsl_12`, by 22–32 rather than 37–42;
     only new data could test its freq369 gain independently.
2. **Individual differences, not guessing.**
   - Once each person's ability is modelled (SD 1.4–1.6 logits), every
     theory drives the guessing rate to zero.
   - Earlier fits had attributed 14–46% of choices to guessing, which was
     really between-person variability.
   - The choice of objective also reorders the incumbents. Fazly ranks 2nd
     of 16 under item accuracy but 14th of 19 under the random-ability
     likelihood.
3. **The debate found a persistent blind spot.**
   - The generated family wins every query on load and ambiguity, such as
     the cost of an extra object per trial and near-floor high-ambiguity
     designs. Fazly misses these by up to 16 SE.
   - Fazly wins every query on repetition. In the filtering experiments
     people gain about .17 from late repetitions, regardless of earlier
     exposures. `xsl_14` predicts about .04.
   - Two qualifications. The advocates saw the human data when choosing
     queries, so each side winning its own is expected. And fazly's match
     depends on having been fitted to other filtering conditions: with that
     experiment held out whole, fazly predicts it worst of the four theories
     tested.
   - Under the stricter gate, none of 9 revisions fixed this. Those that
     moved the query most cost 31–34 held-out NLL. Within this lineage,
     fitting the repetition effect costs fit elsewhere.
4. **What the comparison metrics add** (complexity, similarity and
   revision measures from the main AutoCog analyses):
   - Held-out rank tracks parameter count and code length, but not
     flexibility: later theories fit better within the same range of
     behaviour.
   - Code similarity predicts behavioural similarity (Mantel .71–.77).
   - The first steps (kachergis → `xsl_01` → `02` → `03`) were full
     rewrites; `xsl_03` undid `xsl_02` and behaves almost like `xsl_01`.
     After that, two revisions, `xsl_04` and `xsl_09`, made nearly all the
     progress toward people's condition means, but only `xsl_09` also
     gained held out. The debate revisions rewrote much
     code but barely changed predictions.
   - Two queued designs (ambiguity, object load) barely separate the
     leading theories; retroactive reappearance separates them well. The
     most separating experiments overall are existing corpus conditions.
5. **Nine experiments are queued, and three stand out.** All were accepted
   at power ≥ .84, eight at ≥ .96. Three are ready for a human run:
   - **Trial order at matched counts** separates all three theories:
     `xsl_14` −.18, kachergis +.17, fazly .00.
   - **Mutual exclusivity with known objects** also separates all three:
     .26 / .48 / .00.
   - **Retroactive object reappearance** isolates interference. All
     interference theories predict a cost of .13–.33; fazly, kachergis and
     the uncfam models predict exactly zero.
   - Three other designs are largely answered by existing corpus conditions.
     In the clearest case, kachergis is already refuted by condition 221.
6. **Process lessons.**
   - Fitting reliability mattered as much as the theories: single-start
     fits missed optima by up to 421 NLL.
   - BIC admitted overfitting.
   - The LLM leaked held-out information by hard-coding fitted values.
   - Whole-corpus fitting can silently switch off a mechanism the debate
     asked for.
   - The designer's rationales are sometimes wrong in sign, so only computed
     predictions should be trusted.
   - Cross-validation folds were warm-started from the full-corpus fit and
     split sibling conditions across folds. Both flattered some scores, and
     a metric (weighted SSE) was computed against the wrong prediction until
     a review caught it.

## Obvious next steps

0. **Finish changing the score.** Cold-started CV on folds grouped by
   experiment is now the default accept gate; the stored leaderboard still
   has to be re-scored that way (the next run does it first). Add several
   fold seeds and intervals on NLL differences: on one split, fold-level
   optimiser noise (about 20 NLL) is as large as the gaps in the top
   cluster.
1. **Run the three strongest designs on people.**
   - Export the trial-order, mutual-exclusivity and retroactive-reappearance
     designs to a jsPsych timeline.
   - Pre-register them with the frozen predictions.
   - Add a "neither theory" outcome, since people matched neither theory on
     the filtering data.
   - The results become new corpus conditions and a direct test of the
     queue.
2. **Tighten Phase 3.**
   - Add a corpus-redundancy check that rejects designs the existing data
     already decide.
   - Push the designer toward diverse designs. Three kachergis vs fazly
     designs reused the same one-word-per-trial lever.
   - Target the open filtering interaction (early × late exposure), where
     both leading theories are wrong.
3. **Break out of the single lineage.**
   - Seed generation from fazly with load-dependent encoding, or from a
     hybrid with both mechanisms, to measure the repetition-versus-load
     trade-off directly.
   - Try a second generator LLM.
4. **Evaluate once on the sealed holdouts**, reporting adults and children
   separately. This guards against having overfit the fixed CV split over
   many rounds.
5. **Housekeeping.**
   - Reparameterise the commitment-gated family along the lesion study's
     lines (drop `xi`, `lam`, `Mmax`, `p`); it held its lead on a second
     fold seed.
   - Fix the guessing rate at 0.
   - (Done since the last revision: every incumbent now has a cold grouped
     score at the robust budget, and the tilles port follows the corrected
     XSLmodels `tilles()`, gaining 25 held-out NLL; it is still the weakest
     scored incumbent apart from Bayesian_decay.)
6. **Later: mode A** (sequential unsealing of the corpus), for a
   data-efficiency comparison with the bakeoff.

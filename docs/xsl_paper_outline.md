# Paper outline: automated theory discovery for cross-situational word learning

*Draft outline, 2026-12-07. Sources: [`xsl_summary.md`](xsl_summary.md),
[`xsl_mode_b_report.md`](xsl_mode_b_report.md); summary figure
[`figures/xsl_summary_figure.png`](figures/xsl_summary_figure.png)
(`scripts/xsl/summary_figure.py`).*

## Working title

**Machine-generated theories of word learning out-predict two decades of
cognitive models, using existing data alone**

Alternatives:
- "Language models as theorists: discovering mechanisms of
  cross-situational word learning from a pooled corpus"
- "An automated scientist proposes, tests and designs experiments for
  theories of word learning"

## The one-paragraph pitch (Science / Nature framing)

How children and adults map words to referents amid ambiguity has been
modelled for twenty years. Dozens of models exist, but none generalises
across the field's experiments. We pooled 47 published experiments (1,609
adults) and asked a large language model to act as a theorist. It proposed
mechanisms as executable code, fitted each to the data, critiqued it and
revised it. Its theories predict whole held-out experiments substantially
better than every published model. A lesion analysis reduces them to a
compact, interpretable account: interference-limited associative learning,
plus a self-reinforcing commitment to a word's dominant referent, plus one
form of competition between words. An adversarial debate between theories
isolates the one effect no model captures. The system then designs new
experiments on which the theories make opposite, pre-registered
predictions. [**Needs:** the human results of those experiments; see
*Before submission*.]

## Abstract (≈150 words; numbers to be finalised)

> Cross-situational word learning, inferring word meanings from their
> co-occurrence statistics across ambiguous scenes, is a core problem in
> language acquisition, with many competing computational accounts. Here
> we show that a language-model-driven discovery loop, given only existing
> data from 47 experiments with 1,609 adults, generates theories that
> predict held-out experiments better than all six leading published models
> (by 170–740 log-likelihood units on whole held-out experiments). Lesioning
> the best theory shows that three ingredients carry its success:
> interference-limited associative updating, a commitment process that
> strengthens a word's dominant referent, and competition between words
> for objects. An automated debate between theories pinpoints a residual
> failure, late-repetition gains after early ambiguous exposure, that no
> model captures. Finally, the system designs new experiments that separate
> the leading theories. [In a pre-registered study, people … ] Automated
> theorising can extract new, testable mechanisms from data a field already
> has.

## Main text (≈3,000 words; 4 figures)

### 1. Introduction (≈500 words)
- The problem: learning word meanings under referential uncertainty;
  cross-situational learning as the leading paradigm. Models fall into
  associative, hypothesis-testing and Bayesian families. Each fits its own
  experiments, and no consensus exists.
- The bottleneck is theory generation and comparison, not data. The
  XSLmodels corpus pools 47 conditions, with per-person responses.
- Automated science so far has mostly discovered equations in physical
  data or optimised experiments. Here an LLM writes mechanistic cognitive
  theories as code; they are fitted and scored on held-out experiments.
- Contribution: (i) generated theories beat the field's models out of
  sample; (ii) lesions turn them into an interpretable mechanism; (iii)
  debate localises what is still missing; (iv) the system proposes decisive
  experiments.

### 2. Results

**2.1 A closed loop that proposes, fits and critiques theories** (Fig. 1)
- Theories are prose plus `learn(trials) → association matrix`, scored with
  a Luce choice rule.
- The likelihood is per-person, with random ability. Between-person
  variability (SD ≈ 1.5 logits) replaces the large guessing rates fitted by
  earlier group-level objectives; that is a finding in its own right.
- Score: held-out NLL, with whole experiments held out and every fold fitted
  from a cold start. Incumbents are ported exactly from R (≤ 2e-13) and
  fitted at the same budget.

**2.2 Generated theories out-predict published models** (Fig. 2a, c)
- All of `xsl_03`–`14` beat all six incumbents. The best incumbent is
  uncfam_gamma; the generated theories lead it by 127–193, and kachergis by
  170–235.
- Progress came in three steps that survive held-out testing: kachergis →
  `xsl_01` (interference instead of global decay, mutual-responsibility
  credit) → `xsl_03`–`08` → `xsl_09`–`14` (commitment). Later revisions are
  ties.
- Fits per condition: r = .83 against .65–.68 for incumbents (Fig. 2c;
  full-corpus fits).

**2.3 Lesions reveal a compact mechanism** (Fig. 3)
- Reducing 15 parameters to 11 loses nothing (−37 held out; −22 on a second
  fold and optimiser seed).
- The commitment boost is essential (+75 without it). Claim exclusion, the
  generator's own headline idea, is dispensable (removing it gives −5 to
  −10). One form of word–word competition is needed.
- Resulting account: interference-limited learning + temporal contiguity +
  commitment boost + test-time competition.

**2.4 Adversarial debate localises a shared blind spot** (Fig. 2b, Fig. 4)
- The debate's queries split along a clean line. Load and ambiguity effects
  favour the generated family; incumbents miss them by up to 16 SE. Late
  repetition after early exposure favours fazly.
- People gain ≈ .17 from late repetitions at every level of early exposure.
  The generated family predicts ≈ .04; the incumbents predict a gain that
  shrinks with early exposure.
- Under a gate requiring revisions to fix this, 9 of 9 failed without
  costing fit elsewhere. This points to a missing mechanism, not a missing
  parameter.

**2.5 Designing decisive experiments** (Fig. 4)
- The system wrote design generators; power was estimated by simulating
  experiments from each fitted theory with parameter uncertainty. Nine
  designs were accepted, with predictions frozen and hashed.
- Two designs separate all three theories at once: trial order, and mutual
  exclusivity with known objects. One isolates interference: retroactive
  object reappearance.
- [**Needs:** human data, N = 50 per arm, pre-registered.]

### 3. Discussion (≈600 words)
- What the mechanism says about word learning:
  - commitment as a soft, self-reinforcing hypothesis inside an associative
    learner bridges the associative and hypothesis-testing accounts;
  - interference, not decay, explains load effects.
- What automated theorising contributes, and its limits:
  - one lineage, one LLM;
  - adaptive search over a fixed corpus (hence held-out experiments and
    sealed holdouts);
  - LLM rationales were sometimes wrong in sign, so only computed
    predictions count.
- Methodological lessons for automated science:
  - warm-started CV and split near-replicates inflated early scores (by up
    to 30–90 NLL);
  - LLMs leak fitted values into "fixed" constants;
  - whole-corpus fitting can switch off a mechanism a debate asked for.
  These are general hazards for LLM-driven discovery.

### 4. Methods (online; ≈3,000 words)
- Corpus and export; per-person responses; sealed holdouts.
- Theory representation and the index shuffle (guards against exploiting
  the diagonal convention).
- Likelihood: random ability, numerical integration, guessing rate.
- Fitting: differential evolution, restarts, budgets; cross-validation by
  experiment family; bootstrap over conditions.
- Generator loop: prompts, critic, accept gate, refitting of pinned
  constants.
- Debate: corpus queries, bootstrap SE, arbiter, gates.
- Design generation: validator, power simulation, freezing.
- Incumbent ports and parity tests.
- LLM details (model, cost ≈ $8, full logs released).

## Figures

| fig | content | status |
|---|---|---|
| 1 | Schematic of the loop: corpus → generator (theory as code) → fit and cross-validate → critic → leaderboard; debate; design queue. One example theory as code | to draw |
| 2 | **Summary figure** (`figures/xsl_summary_figure.png`): (a) held-out NLL vs kachergis, all theories; (b) late-repetition gain by early exposure, people vs theories; (c) predicted vs human accuracy per condition for xsl_14, kachergis and fazly | draft done |
| 3 | Lesion study: Δ held-out NLL per lesion, two seeds; the mechanism diagram of the reduced theory | data done |
| 4 | Prospective designs: the three lead designs (schematic trial sequences), each theory's frozen prediction, and (later) human results | predictions done; human data needed |

Extended Data:
- the theory lineage (code similarity vs behavioural similarity, Mantel
  .71–.77);
- the objective comparison (multinomial, binomial, random ability);
- warm vs cold vs grouped CV;
- debate ledger;
- all nine designs;
- the incumbent parity table.

## Before submission: what a Nature / Science reviewer will ask for

1. **A prospective test.** Run the trial-order, mutual-exclusivity and
   retroactive-reappearance designs on people, pre-registered with the
   frozen predictions and a "neither theory" outcome. Without this the
   paper is a strong *Nature Human Behaviour* / *PNAS* / *Psych Review*
   paper. With it, and especially if the generated theory's opposite-sign
   prediction on trial order holds, it is a *Nature* / *Science* paper.
2. **The sealed holdouts**, evaluated once: adults and children reported
   separately, reduced theory vs best incumbent.
3. **Robustness to the generator**: a second LLM, and a second lineage
   seeded from a different incumbent. Shows the result is not one lucky
   trajectory.
4. **Several fold seeds** for the headline comparison, with intervals. The
   top-cluster ordering is within optimiser noise (≈ 20 NLL), so the paper
   should claim the cluster and the lesioned mechanism, not `xsl_14`.
5. **Hypothesis-testing models** (propose-but-verify, pursuit) in the
   comparison, even with an approximate likelihood: reviewers from that camp
   will expect them.
6. **A cleaner final theory**: write up the lesioned 10–11-parameter model
   as one readable algorithm, refit, and use it as "the" discovered theory.
7. **Release**: code, corpus export, all prompts and responses, frozen
   design queue with hashes.

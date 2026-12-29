# The lean model of cross-situational word learning

*2026-12-11. The generated theory `xsl_09`, reduced by the lesion study
([`results/xsl/lesion_xsl_09`](../results/xsl/lesion_xsl_09/note.md)) and written as one
algorithm. Reference implementation: [`scripts/xsl/lean_model.py`](../scripts/xsl/lean_model.py).
`tests/test_xsl_lean_model.py` checks that it matches `xsl_09`'s code at the lean settings, on
every fold's fitted parameters.*

## In one paragraph

The learner keeps a strength for every word–object pair. On each trial, the words and objects
on screen share a limited amount of attention, and each pair's credit is its share of both the
word's attention and the object's. Pairs that are already strong attract more credit. A pair
that also co-occurred a trial or two ago gets a recency boost. Learning one pair weakens its
word's and object's links to everything off screen: forgetting comes from interference, not
from time passing. Once one object holds most of a word's association, the word *commits*:
from then on that pair is strengthened many times faster than any other. Sparse or frequent
designs therefore snowball into confident mappings, while dense, ambiguous designs never reach
the threshold and stay diffuse. At test, an object that other words claim strongly is
discounted, and people differ in overall ability.

## Scores

Held-out NLL, cold-started, 5 folds that hold out whole experiment families (lower is better):

| model | parameters (k) | held-out NLL |
|---|---|---|
| **lean** | 11 | **16,965.5** (second seed 16,965.4) |
| lean without claim exclusion (step 3 below) | 11 | 16,960.1 (16,954.9) |
| `xsl_09`, the theory it came from | 15 | 17,002.5 |
| uncfam_gamma, the best incumbent | 6 | 17,171.0 |
| kachergis | 5 | 17,213.8 |

k counts every fitted parameter, including the guessing rate and the ability spread. The gain
over `xsl_09` was found on the same folds it is scored on, so it is optimistic. A second fold
and optimiser seed gives a smaller margin (22 rather than 37).

## The algorithm

**State.** For words *w* and objects *o*:
- association strengths *M*(*w*, *o*), starting at 0;
- a recency trace *R*(*w*, *o*), starting at 0.

**For each training trial** with words *W* and objects *O* on screen (*n_W* words, *n_O*
objects), using the strengths *M* as they stood at the start of the trial:

1. **How committed is each word?** A word's *share* in object *o* is its strength there,
   relative to all its associations:

   share(*w*, *o*) = *M*(*w*, *o*) / (Σ over all objects *M*(*w*, ·) + 0.3)

   Let best(*w*) be its largest share. The word's commitment is a steep sigmoid around
   threshold *th*:

   commit(*w*) = 1 / (1 + exp(−8 · (best(*w*) − *th*)))

   With *th* ≈ .85, a word commits only when one object holds about 85% of its association.

2. **Boost.** For each on-screen pair:

   boost(*w*, *o*) = 1 + *r* · *R*(*w*, *o*) + *kc* · commit(*w*) · (share(*w*, *o*) / best(*w*))⁴

   - The recency term rewards a pair that co-occurred recently.
   - The commitment term is about 1 only for the committed word's dominant object; the 4th
     power makes it negligible for the others. With *kc* ≈ 16–40, a committed pair gains
     roughly 20–40 times more per exposure than an uncommitted one.

3. **Claims** (claim exclusion; the lesion study found it can be dropped). Object *o* is
   claimed for word *w* by the other on-screen words, in proportion to their commitment to *o*:

   claimed(*w*, *o*) = min(1, Σ over *w'* in *W*, *w'* ≠ *w* of commit(*w'*) · share(*w'*, *o*))

4. **Interference.** Every association between an on-screen word and an off-screen object, or
   an off-screen word and an on-screen object, is multiplied by (1 − δ), where

   δ = min(.95, *d* · (*n_W* · *n_O* / 12)^0.07)

   Associations among the on-screen items are not weakened here; they are updated in step 5.
   Pairs with neither item on screen are untouched.

5. **Credit.** Let pull(*w*, *o*) = (*M*(*w*, *o*) + 0.1)^*s* for each on-screen pair: strong pairs
   pull more credit (*s* ≈ .34 makes this gentle). Each pair's credit is the product of two
   shares:

   to_word(*w*, *o*) = pull(*w*, *o*) · (1 − claimed(*w*, *o*)) / Σ over *O* of the same

   to_object(*w*, *o*) = pull(*w*, *o*) / Σ over *W* of pull(·, *o*)

   - to_word is the pair's share of the word's attention. Claimed objects are excluded, and
     their credit goes to the word's other objects.
   - to_object is the pair's share of the object's attention.

   Then

   *M*(*w*, *o*) ← *M*(*w*, *o*) + 6 · *A*(*n_O*) · boost(*w*, *o*) · to_word(*w*, *o*) · to_object(*w*, *o*)

   where *A*(*n*) = 1 / (1 + √(2*n*)) is the attention available on a trial with *n* objects. The
   learning rate 6 is fixed; it fitted at its upper bound on every fold.

6. **Recency.** All of *R* is multiplied by *ρ* (≈ .16, so the trace lasts about one trial).
   Then *R*(*w*, *o*) = 1 for every on-screen pair.

**At test,** word *w* is shown with candidate objects:

7. **Test-time competition.** Discount objects that other words also claim:

   *S*(*w*, *o*) = *M*(*w*, *o*) · (*M*(*w*, *o*) / (Σ over all words *M*(·, *o*) + 0.05))^*b* + *fl*

8. **Choice.** Use the Luce rule with exponent *ch_dec*: P(*o* | *w*) = *S*(*w*, *o*)^*ch_dec* /
   Σ over candidates *S*(*w*, ·)^*ch_dec*.

9. **People.**
   - A person's log-odds of choosing correctly are shifted by their ability *u* ~
     N(0, ability_sd²), and a guessing rate is mixed in.
   - Fitted, ability_sd ≈ 1.45 logits and the guessing rate stays at its floor of .001.
   - Group-level accuracy is the average over ability.

## Parameters

There are 9 fitted parameters in the learner and choice rule, plus the guessing rate and
ability spread. The values below are medians over the 5 fold fits, with the range in brackets.

| | role | fitted value | lesion result |
|---|---|---|---|
| *d* | interference per trial | .14 (.11–.19) | — |
| *s* | how much strong pairs attract credit | .34 (.18–.35) | — |
| *r* | recency boost | 3.0 (2.1–3.0, upper bound) | removing *r* and *ρ* costs 18 |
| *ρ* | recency fade per trial | .16 (.13–.39) | |
| *th* | commitment threshold | .85 (.75–.86) | |
| *kc* | committed-pair gain | 28 (16–40, upper bound) | **removing it costs 75** |
| *b* | test-time competition | .33 (0–.80) | removing it costs 6 |
| *fl* | floor | .001 (.001–.017) | |
| *ch_dec* | choice decisiveness | .33 (.30–.41, near lower bound) | |
| ability_sd | spread of people's ability | 1.45 (1.39–1.48) | |
| lapse | guessing rate | .001 (at floor) | |

**Fixed constants**, from `xsl_09`'s code:
- learning rate 6;
- 0.1 added before the power *s*;
- commitment-sigmoid slope 8;
- interference growth exponent 0.07;
- pseudo-counts 0.3 (word share) and 0.05 (object share);
- attention scale 0.5 in *A*(*n*).

**What the lesion study removed from `xsl_09`:**
- *λ* and *ξ* were pinned at their bounds (6 and 1).
- Saturation was removed (`Mmax` → ∞).
- The scaling of interference by object count was removed (*p* = 0).

Removing the commitment boost *and* claim exclusion together costs 150.

## What carries it, and what is still open

- **Three ingredients do the work:** interference-limited, mutually normalised credit (steps
  4–5, from `xsl_01`/`03`), recency (steps 2 and 6), and the commitment boost (steps 1–2).
- **Competition between words is needed in one form.** Claim exclusion (step 3) and test-time
  competition (step 7) each cost little to remove alone (−5 and +6). Removing both costs 37.
  The simplest variant drops step 3 and scores best (16,960). Treat step 3 as optional.
- **Two parameters sit at bounds, and they trade off.** *kc* hits its upper bound on some folds
  and trades off against *th*: a larger boost with a later threshold fits about as well.
  *r* also hits its bound. Widening the bounds and refitting is a cheap next check.
- **It misses the late-repetition gain** that the debate found. In the filtering experiments
  people gain about .17 from late repetitions whatever their early exposure, and the model
  predicts about .04.

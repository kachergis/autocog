# order_matched_counts_novelty_capture

Frozen design `order_matched_counts_novelty_capture_71c651e9ab` (sha256 `71c651e9abec4e659858dee5936bd191af5839004f03350f28fe371b24d362e3`), frozen 2026-10-20T05:49:09.140263+00:00, built to discriminate **kachergis** and **inc_fazly**. Exported by `scripts/xsl/export_jspsych.py`.

## Design

One arm: 12 words, 24 objects, 72 training trials in a fixed order, then 12 test items (6 late, 6 early). Planned N = 50.

**Rationale (written by the designer; check it against the predictions below).** Both theories reach the same word-referent counts here, so any difference comes from how they use order. Each word has two objects: a referent R and a decoy D. R is always seen with the word more often than D (rS+k versus 1+k), and these counts are identical in both item groups. Only the order differs. 'Early' words have R seeded alone first, then k ambiguous [R,D] trials, then D alone once. 'Late' words have D seeded alone once, then k ambiguous trials, then R alone rS times. All trials have one word. In that case inc_fazly's alignment of an object is normalised only across the words in the trial, so it is essentially order-free co-occurrence counting. Its small first-exposure penalty is the same in both groups, so it predicts no difference. Kachergis weights attention by exp(B*entropy) of the object, with B about 5.3. In an ambiguous trial the object that is still unfamiliar (high column entropy) takes almost all of the attention, even when its pair is weaker. In 'early' words, the ambiguous trials therefore go to the decoy D and erode the early advantage of R. In 'late' words, they go to R, the newcomer, and add to R's alone trials. Kachergis therefore predicts a large recency/novelty advantage for late-introduced referents at matched counts. Fazly predicts about zero. The contrast is a within-arm item-type difference. It differs only in presentation order and in which of the two objects is correct, and the objects are randomly assigned to groups.

## Pre-registered decision rule

Contrast, computed on per-item mean accuracy across participants:

```python
def contrast(acc, groups):
    a = acc['x']
    g = groups['x']
    return a[g == 'late'].mean() - a[g == 'early'].mean()
```

A value above **+0.0789** favours `kachergis`. Simulated power at N = 50: 0.988 (P(correct decision | kachergis) 0.988, | inc_fazly 0.994). Add a third outcome before running: a value outside every theory's predictive interval supports neither.

## Frozen predictions (every theory on the leaderboard)

| theory | predicted contrast |
|---|---|
| xsl_12 | -0.2284 |
| xsl_10 | -0.1945 |
| xsl_09 | -0.1945 |
| xsl_13 | -0.1924 |
| xsl_14 | -0.1807 |
| xsl_11 | -0.1541 |
| xsl_08 | -0.0480 |
| xsl_05 | -0.0268 |
| xsl_06 | -0.0258 |
| xsl_04 | -0.0131 |
| xsl_07 | -0.0092 |
| inc_fazly | -0.0073 |
| baseline | +0.0000 |
| inc_bayesian_decay | +0.0000 |
| inc_uncfam_gamma | +0.0132 |
| inc_tilles | +0.0187 |
| xsl_03 | +0.0308 |
| inc_uncfam_attention | +0.1416 |
| kachergis | +0.1651 |

## Running it

Serve the folder over HTTP (e.g. `python -m http.server` here, then open `index.html`), or upload it to JATOS, Pavlovia or Cognition.run. Settings go in `XSL_CONFIG` in `index.html`:

- `imageFiles`: list of image URLs, at least 24. Without it the runtime draws coloured shapes, which are easy to name: **piloting only**. Use novel-object images like those of the corpus experiments.
- `audioFiles`: `{pseudoword: url}`. Without it words are spoken by the browser's speech synthesis, whose voice differs across browsers: **piloting only**.
- `completionUrl`: e.g. a Prolific completion link. Prolific's `PROLIFIC_PID`, `STUDY_ID` and `SESSION_ID` URL parameters are recorded with every row.
- `onFinish`: function(jsPsych) to save `jsPsych.data.get()` to a server. `saveLocalCsv` (default true) downloads a CSV, for piloting.
- `?debug=1` in the URL: 20x faster training, words printed, no CSV download (for checking a build).
- Timing: `objectOnsetMs` (1000), `wordMs` (1000 per word), `postWordsMs` (500), `itiMs` (500).

Fixed across participants: the training sequence and its order (the predictions were computed on it). Randomised per participant: which pseudoword and picture stand for each design label, the order words are spoken within a trial, object positions, and the test order. None of these change a theory's prediction.

Data: one row per trial. Test rows have `word`, `correct_object`, `chosen_object`, `correct` and `group` (the item type the contrast uses); the last row has the participant's `word_map` and `object_map`.

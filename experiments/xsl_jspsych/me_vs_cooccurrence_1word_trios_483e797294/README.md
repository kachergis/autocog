# me_vs_cooccurrence_1word_trios

Frozen design `me_vs_cooccurrence_1word_trios_483e797294` (sha256 `483e7972944d7a321cdbef4ecb359cb524ecea40dfe13ab9eaaa029570f56326`), frozen 2026-10-20T05:43:19.188651+00:00, built to discriminate **kachergis** and **inc_fazly**. Exported by `scripts/xsl/export_jspsych.py`.

## Design

One arm: 18 words, 30 objects, 66 training trials in a fixed order, then 18 test items (6 ctrl, 6 me, 6 known). Planned N = 50.

**Rationale (written by the designer; check it against the predictions below).** The theories differ in where competition lies. Kachergis spreads attention across the objects within a trial, weighting each by its uncertainty (column entropy) and familiarity. Objects that already have a strong partner are therefore down-weighted, which gives a strong mutual-exclusivity bias. Fazly normalises alignments across the words competing for an object. With one word per trial there is no competition, so it reduces to co-occurrence counting. It cannot use the fact that an object already belongs to another word. Design: 6 known words are first taught with their objects in 1x1 trials. Then each of 6 'ME' words is always shown alone with the same 3 objects: one novel target and 2 known objects (the referents of other, already learned words). Each of 6 'control' words is always shown with 3 novel objects. Within each trio the objects co-occur identically with the word on every trial. Cross-trial statistics therefore cannot identify the target, and only the known/novel status of the objects can. Kachergis should pick the novel target in ME trios, because known objects have low entropy and get little attention. Fazly gives equal association to all three objects, so it sits at 1/3 on both item types. The control items are matched on trio structure and number of exposures, and they remove any generic offset. The contrast is a within-arm item-type difference.

## Pre-registered decision rule

Contrast, computed on per-item mean accuracy across participants:

```python
def contrast(acc, groups):
    a = acc['main']
    g = groups['main']
    return a[g == 'me'].mean() - a[g == 'ctrl'].mean()
```

A value above **+0.2379** favours `kachergis`. Simulated power at N = 50: 1.000 (P(correct decision | kachergis) 1.000, | inc_fazly 1.000). Add a third outcome before running: a value outside every theory's predictive interval supports neither.

## Frozen predictions (every theory on the leaderboard)

| theory | predicted contrast |
|---|---|
| inc_fazly | +0.0000 |
| baseline | +0.0000 |
| inc_bayesian_decay | +0.0399 |
| xsl_05 | +0.0877 |
| xsl_04 | +0.0887 |
| xsl_06 | +0.0897 |
| xsl_08 | +0.1022 |
| xsl_03 | +0.1144 |
| xsl_09 | +0.1809 |
| xsl_10 | +0.1809 |
| xsl_12 | +0.1838 |
| xsl_11 | +0.2013 |
| xsl_13 | +0.2209 |
| xsl_14 | +0.2558 |
| xsl_07 | +0.2993 |
| inc_tilles | +0.3472 |
| inc_uncfam_gamma | +0.4737 |
| kachergis | +0.4758 |
| inc_uncfam_attention | +0.5022 |

## Running it

Serve the folder over HTTP (e.g. `python -m http.server` here, then open `index.html`), or upload it to JATOS, Pavlovia or Cognition.run. Settings go in `XSL_CONFIG` in `index.html`:

- `imageFiles`: list of image URLs, at least 30. Without it the runtime draws coloured shapes, which are easy to name: **piloting only**. Use novel-object images like those of the corpus experiments.
- `audioFiles`: `{pseudoword: url}`. Without it words are spoken by the browser's speech synthesis, whose voice differs across browsers: **piloting only**.
- `completionUrl`: e.g. a Prolific completion link. Prolific's `PROLIFIC_PID`, `STUDY_ID` and `SESSION_ID` URL parameters are recorded with every row.
- `onFinish`: function(jsPsych) to save `jsPsych.data.get()` to a server. `saveLocalCsv` (default true) downloads a CSV, for piloting.
- `?debug=1` in the URL: 20x faster training, words printed, no CSV download (for checking a build).
- Timing: `objectOnsetMs` (1000), `wordMs` (1000 per word), `postWordsMs` (500), `itiMs` (500).

Fixed across participants: the training sequence and its order (the predictions were computed on it). Randomised per participant: which pseudoword and picture stand for each design label, the order words are spoken within a trial, object positions, and the test order. None of these change a theory's prediction.

Data: one row per trial. Test rows have `word`, `correct_object`, `chosen_object`, `correct` and `group` (the item type the contrast uses); the last row has the participant's `word_map` and `object_map`.

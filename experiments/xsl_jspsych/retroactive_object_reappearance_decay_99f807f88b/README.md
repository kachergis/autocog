# retroactive_object_reappearance_decay

Frozen design `retroactive_object_reappearance_decay_99f807f88b` (sha256 `99f807f88bb2272d5ca664e973168fdf55067e568496d225064ec7055be66d18`), frozen 2026-10-20T04:40:27.089876+00:00, built to discriminate **xsl_14** and **inc_fazly**. Exported by `scripts/xsl/export_jspsych.py`.

## Design

One arm: 27 words, 27 objects, 63 training trials in a fixed order, then 18 test items (9 ctrl, 9 foil). Planned N = 50.

**Rationale (written by the designer; check it against the predictions below).** The design targets one mechanism difference: xsl_14 has retrieval-induced interference and decay, and inc_fazly has none. In xsl_14, every time an object appears in a trial, M[:, objs] is multiplied by (1 - deff). That erodes every word's association to that object, including pairs learned earlier. Carrier words that co-occur with the object also add to its column mass, which lowers the old word's column-share term at test. In inc_fazly, a word's meaning probabilities are updated only when that word is heard, so later trials that do not contain the word cannot change its row. In block 1, 18 word-object pairs are trained identically (2x2 trials, interleaved). Half of them (the 'foil' set) then have their objects reappear many times in block 2 as distractors beside new carrier words. The other half ('ctrl') are never touched again. Foil and ctrl items are assigned at random and trained identically, so the contrast is a within-arm, within-person item contrast. Person ability cancels, which gives high power. The only difference between the item types is whether the object reappears later with other words. xsl_14 predicts that foil items are forgotten and ctrl items are better. inc_fazly predicts no difference, because the foil words' rows are untouched.

## Pre-registered decision rule

Contrast, computed on per-item mean accuracy across participants:

```python
def contrast(acc, groups):
    g = groups['x']
    a = acc['x']
    return a[g == 'ctrl'].mean() - a[g == 'foil'].mean()
```

A value above **+0.0778** favours `xsl_14`. Simulated power at N = 50: 0.993 (P(correct decision | xsl_14) 0.993, | inc_fazly 0.997). Add a third outcome before running: a value outside every theory's predictive interval supports neither.

## Frozen predictions (every theory on the leaderboard)

| theory | predicted contrast |
|---|---|
| kachergis | -0.0004 |
| inc_fazly | +0.0000 |
| baseline | +0.0000 |
| inc_uncfam_gamma | +0.0001 |
| inc_uncfam_attention | +0.0007 |
| inc_bayesian_decay | +0.0193 |
| xsl_09 | +0.1330 |
| xsl_10 | +0.1337 |
| xsl_14 | +0.1555 |
| xsl_13 | +0.1582 |
| xsl_11 | +0.1749 |
| xsl_04 | +0.1949 |
| xsl_05 | +0.1950 |
| xsl_06 | +0.1990 |
| xsl_12 | +0.2041 |
| xsl_07 | +0.2414 |
| xsl_08 | +0.2510 |
| xsl_03 | +0.2550 |
| inc_tilles | +0.3290 |

## Running it

Serve the folder over HTTP (e.g. `python -m http.server` here, then open `index.html`), or upload it to JATOS, Pavlovia or Cognition.run. Settings go in `XSL_CONFIG` in `index.html`:

- `imageFiles`: list of image URLs, at least 27. Without it the runtime draws coloured shapes, which are easy to name: **piloting only**. Use novel-object images like those of the corpus experiments.
- `audioFiles`: `{pseudoword: url}`. Without it words are spoken by the browser's speech synthesis, whose voice differs across browsers: **piloting only**.
- `completionUrl`: e.g. a Prolific completion link. Prolific's `PROLIFIC_PID`, `STUDY_ID` and `SESSION_ID` URL parameters are recorded with every row.
- `onFinish`: function(jsPsych) to save `jsPsych.data.get()` to a server. `saveLocalCsv` (default true) downloads a CSV, for piloting.
- `?debug=1` in the URL: 20x faster training, words printed, no CSV download (for checking a build).
- Timing: `objectOnsetMs` (1000), `wordMs` (1000 per word), `postWordsMs` (500), `itiMs` (500).

Fixed across participants: the training sequence and its order (the predictions were computed on it). Randomised per participant: which pseudoword and picture stand for each design label, the order words are spoken within a trial, object positions, and the test order. None of these change a theory's prediction.

Data: one row per trial. Test rows have `word`, `correct_object`, `chosen_object`, `correct` and `group` (the item type the contrast uses); the last row has the participant's `word_map` and `object_map`.

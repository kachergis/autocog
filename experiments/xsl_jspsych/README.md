# Phase 3 designs as jsPsych experiments

The three lead designs from the Phase 3 queue, exported by
`scripts/xsl/export_jspsych.py` (rerun it after changing `runtime/xsl.js`).
Each folder is self-contained: `index.html`, the frozen design (`design.js`),
the runtime (`xsl.js`), and a README with the pre-registered decision rule
and every theory's frozen prediction.

| folder | contrast | separates |
|---|---|---|
| `order_matched_counts_novelty_capture_71c651e9ab` | late minus early words, matched co-occurrence counts | xsl_14 −.18, kachergis +.17, fazly .00 |
| `me_vs_cooccurrence_1word_trios_483e797294` | mutual-exclusivity minus control trios | xsl_14 +.26, kachergis +.48, fazly .00 |
| `retroactive_object_reappearance_decay_99f807f88b` | control minus foil pairs after objects reappear | interference theories +.13–.33, fazly and kachergis .00 |

Run each design on separate, naive participants (N = 50 each): the
predictions assume no prior exposure to the paradigm.

Before a real run, replace the placeholder stimuli (generated shapes and
browser speech synthesis) with novel-object images and recorded pseudowords:
see `imageFiles` and `audioFiles` in each design's README. Append `?debug=1`
to the URL to check a build quickly.

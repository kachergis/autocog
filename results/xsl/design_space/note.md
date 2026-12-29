# Theory-neutral design space for the XSL experiments

`scripts/xsl/design_space.py` applies the analyses of `scripts/design_space.py` and the
per-team exploration measures of `scripts/compare_teams.py` to the 56 XSL experiments: the
47 corpus conditions and the 9 Phase 3 designs. It complements
[`../compare_theories`](../compare_theories/note.md), which ported `compare_models.py`,
`compare_experiments.py` and `explore_revise.py`. That analysis places an experiment by which
theories it separates. Here an experiment is only the sample of test items it collects. Each
item is described by its word's training history, using 10 size-free features: frequency,
ambiguity, word load, spurious co-occurrence, contextual diversity, unclaimed foils, first and
last exposure, spacing, and AFC size. A Gaussian kernel (σ = .5) compares items. Each
experiment is also compared with random designs of its own format, meaning the same
vocabulary, trial sizes and test format.

Run: `.venv/bin/python scripts/xsl/design_space.py` (about 10 s; 10 matched random designs per
experiment and 20 pooled as the reference). Files: `experiments.csv` (one row per experiment
plus its matched random design), `items.csv`, `groups.csv`, `exploration.csv`, `distances.csv`,
`coords.csv`, `mds.csv`, `mantel.csv`, `design_space_fig4.png`, `design_space_map.png`.

Groups: corpus conditions by experiment family (filt, freq369, temporal_contiguity, other
corpus), designs by the theory pair they were built for.

## 1. Diversity and representativeness (`design_space_fig4.png`)

Each measure is reported as a percentile rank among all 56 experiments and their 56 matched
random designs, after subtracting the mean of 10 random designs of the same format.

| group | n | diversity rank | representativeness rank |
|---|---|---|---|
| Random (matched) | 56 | .70 | .46 |
| all corpus | 47 | .31 | .55 |
| all designs | 9 | .30 | .50 |
| other corpus (2xx, 301, cont_div) | 24 | .20 | .79 |
| temporal_contiguity | 5 | .24 | .80 |
| filt | 12 | .30 | .15 |
| freq369 | 6 | .80 | .24 |
| xsl_14 / fazly designs | 3 | .13 | .87 |
| xsl_14 / kachergis designs | 3 | .57 | .59 |
| kachergis / fazly designs | 3 | .19 | .03 |

- **Both human and AutoCog experiments are less diverse than random designs of their
  format.** On average they sit at the same diversity rank (.31 and .30). A structured design
  repeats one item type (every word at the same frequency, say), while a random schedule
  spreads items over many histories. The one human family that is more diverse than random is
  freq369. It mixes frequencies and contextual diversity by design, and its four conditions
  are among the five most diverse experiments.
- **Representativeness splits by family, not by who designed the experiment.**
  - The standard human designs (2xx, temporal contiguity) and the designs built against fazly
    (`xsl_14`/fazly) are typical of their format.
  - Filtering, freq369 and the kachergis/fazly designs are atypical, and those designs most of
    all (ranks .00–.06). They use one-word trials with novel or hub objects, which a random
    schedule of the same format almost never produces: mean unclaimed-foil share .89 against
    0–.45 elsewhere.
- **The designs did not explore more than the corpus.** Like the human families, AutoCog's
  designs are focused tests, not broad samples. Its novelty is in *where* they sit: see the
  map.

## 2. The map (`design_space_map.png`; MDS of MMD, 2-D variance 52%, stress .37)

- **The corpus families form tight clusters.**

  | family | spread | distance to nearest other experiment |
  |---|---|---|
  | temporal contiguity | .16 | .17 |
  | freq369 | .30 | .31 |
  | filt | .55 | .77 |

  Filtering is the most isolated human family: no other experiment is like it.
- **The designs fill gaps between the human families.**

  | design group | spread | distance to nearest other experiment |
  |---|---|---|
  | kachergis/fazly | .93 | .90 |
  | xsl_14/fazly | .97 | .58 |
  | xsl_14/kachergis | .63 | .41 |

  - The three kachergis/fazly designs form their own region (ME vs co-occurrence,
    hub vs private referent, order-matched counts). Their nearest neighbours are each other,
    and then corpus 221/222 for the order design.
  - Retroactive reappearance is closest to 301 and 225.
  - Synonym competition is closest to the temporal-contiguity designs.
  - Two designs nearly duplicate human ones:
    - massed vs spaced at matched frequency (.22 from freq369-3x3hiCD and cont_div6-12);
    - ambiguity at fixed frequency (.37 from sparse vs dense ambiguity, its sibling design).
- **Within each pair, later designs were novel.** Each design's distance to the nearest earlier
  design for the same pair is .61–.94, close to the within-group spread. The search did not
  propose near-repeats.

## 3. The neutral and theory-based spaces agree (`mantel.csv`)

Distances in the neutral space were compared with the disagreement-profile distances from
`compare_theories` (21 theories, 210 pairs) using a Mantel test (Spearman):

| experiments | r | p |
|---|---|---|
| all 56 | .62 | .001 |
| 47 corpus conditions | .70 | .001 |

Experiments that collect similar items separate the same theories. The agreement is weaker
once the designs are added: designs were chosen to separate theories, so some that look
similar in what they test (e.g. the two ambiguity designs) separate different pairs.

The exploration measures in the profile space follow the same pattern (`exploration.csv`).
The kachergis/fazly designs are the most spread out and the most distant (.93 and .70), and
temporal contiguity is the tightest family (.29).

## Not ported, and caveats

- **`compare_teams.py` step 1**, fitting every model to each team's data, has no separate
  analogue here. Grouped cross-validation by experiment family
  ([`../cv_checks_robust`](../cv_checks_robust/comparison.md)) is that test for XSL. AutoCog's
  revision NLLs are in `compare_theories/revisions.csv`.
- **Corpus conditions have no order,** so novelty relative to earlier experiments is defined
  only for the designs (in Phase 3 queue order).
- **The features are a choice.** They describe each word's own history, plus which foils are
  claimed by co-present words. They do not encode longer-range structure, such as which other
  words a foil later appears with. σ = .5 on features in [0, 1] was not tuned.
- **The reference is uniform over schedules of the experiment's own format,** so
  representativeness asks whether a design is typical given its trial sizes. It does not ask
  whether the format itself is typical.
- **Groups are small** (3 designs per pair), so the intervals in `groups.csv` are wide.

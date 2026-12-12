"""The lean model: `xsl_09` reduced by the lesion study to one readable learner.

Write-up: docs/xsl_lean_model.md. This is the same computation as `xsl_09`'s
`learn` with the lean pins (lam = 6, xi = 1, no saturation, p = 0;
results/xsl/lesion_xsl_09), restructured for reading.
tests/test_xsl_lean_model.py checks that the two agree.
`exclusion=False` gives the lean-excl variant (xi = 0).

Fitted parameters (8 in `learn`, plus the choice exponent `ch_dec`, the
guessing rate and the ability spread, which the scorer uses):
    d    interference: share of competing associations lost per trial
    s    how strongly existing associations attract new credit
    r    boost for a pair that also co-occurred recently
    rho  how fast that recency trace fades per trial
    th   share of a word's association its best object needs to commit
    kc   extra strengthening of a committed word's dominant pair
    b    test-time competition: objects claimed by other words are discounted
    fl   floor added to every association at test
"""

from __future__ import annotations

import numpy as np

# Constants fixed in xsl_09's code (not fitted).
LAM = 6.0        # learning rate (pinned at its bound by the lesion study)
EPS = 0.1        # strength added before ^s, so unseen pairs can gain credit
STEEP = 8.0      # slope of the commitment sigmoid
Q = 0.07         # weak growth of interference with trial size
ROW_PRIOR = 0.3  # pseudo-count in a word's share of its association
COL_PRIOR = 0.05


def attention(n_objects: int) -> float:
    """Attention available per trial: falls with the number of objects shown."""
    return 1.0 / (1.0 + np.sqrt(n_objects / 0.5))


def learn(params: dict, trials, n_words: int, n_objects: int, *, exclusion: bool = True) -> np.ndarray:
    d, s, r, rho = params["d"], params["s"], params["r"], params["rho"]
    th, kc, b, fl = params["th"], params["kc"], params["b"], params["fl"]

    M = np.zeros((n_words, n_objects))       # association strengths
    recent = np.zeros((n_words, n_objects))  # fading trace of recent co-occurrence

    for words, objs in trials:
        words, objs = np.asarray(words), np.asarray(objs)
        here = np.ix_(words, objs)
        old = M[here].copy()                 # strengths of the pairs on screen, before the trial

        # 1. Commitment. A word commits to the extent its best object holds more
        #    than `th` of its association (a soft threshold).
        share = M[words, :] / (M[words, :].sum(1, keepdims=True) + ROW_PRIOR)
        best = share.max(1)
        commit = 1.0 / (1.0 + np.exp(-np.clip(STEEP * (best - th), -30, 30)))
        share_here = share[:, objs]

        # 2. Boost: recency, plus extra gain for a committed word's dominant
        #    object (ratio^4 is ~1 for the dominant object, ~0 for the rest).
        dominance = (share_here / (best[:, None] + 1e-9)) ** 4
        boost = 1.0 + r * recent[here] + kc * commit[:, None] * dominance

        # 3. Claims. An object is claimed by the other words on screen in
        #    proportion to how committed they are to it.
        mine = commit[:, None] * share_here
        claimed = np.clip(mine.sum(0, keepdims=True) - mine, 0.0, 1.0)

        # 4. Interference. Associations of the words and objects on screen with
        #    anything off screen lose a share `decay`.
        decay = min(0.95, d * (len(words) * len(objs) / 12.0) ** Q)
        M[words, :] *= 1.0 - decay
        M[:, objs] *= 1.0 - decay

        # 5. Credit. Each pair's credit is its share of the word's attention
        #    (claimed objects excluded, their credit going to the word's other
        #    objects) times its share of the object's attention.
        pull = (old + EPS) ** s
        to_word = pull * (1.0 - claimed) if exclusion else pull
        to_word = to_word / (to_word.sum(1, keepdims=True) + 1e-12)
        to_object = pull / pull.sum(0, keepdims=True)
        M[here] = old + LAM * attention(len(objs)) * boost * to_word * to_object

        recent *= rho
        recent[here] = 1.0

    # Test: discount objects that other words claim, then add a floor.
    col_share = (M + 1e-9) / (M.sum(0, keepdims=True) + COL_PRIOR)
    return M * col_share ** b + fl + 1e-6

"""Tests for `scripts/design_space.py` (theory-neutral design space).

Closed-form checks:

1. Trial features: unchanged by swapping A and B and by reordering cues;
   their inner product approximates the exact bag-of-cues kernel.
2. Random designs of a given format: size, ranges, no identical options.
3. Diversity: mean pairwise distance between an experiment's trials.
4. Representativeness: mean log similarity to the reference trials, and
   the distance (MMD) between mean embeddings.
5. Percentile ranks and group means with 95% intervals.
6. End to end on the small teams package plus one run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _gauss(X, Y, sigma):
    d2 = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma ** 2))


def _exact_kernel(v, a, b, a2, b2, R, sigma):
    """Exact swap-symmetrised kernel between trials (a, b) and (a2, b2)
    with validities v: the mean of the cue and cue-pair blocks."""
    def cues(a, b, sgn):
        w = 2 * (np.asarray(v) - 0.5)
        d = sgn * (np.asarray(b) - np.asarray(a)) / R
        m = (np.asarray(a) + np.asarray(b)) / (2 * R)
        return np.stack([w, d, m], 1)

    def pairs(a, b, sgn):
        c = cues(a, b, sgn)
        k = len(c)
        return np.array([[c[i, 0], c[i, 1], c[j, 0], c[j, 1]]
                         for i in range(k) for j in range(k) if i != j])

    k1 = np.mean([_gauss(cues(a, b, 1), cues(a2, b2, s), sigma).mean() for s in (1, -1)])
    k2 = np.mean([_gauss(pairs(a, b, 1), pairs(a2, b2, s), sigma).mean() for s in (1, -1)])
    return (k1 + k2) / 2


def test_trial_features_are_symmetric_and_approximate_the_kernel():
    from scripts.design_space import Embedding

    emb = Embedding(n_features=4096, sigma=0.5, seed=0)
    v = np.array([0.9, 0.7, 0.6])
    A = np.array([[3.0, 1.0, 5.0], [0.0, 2.0, 2.0]])
    B = np.array([[1.0, 4.0, 5.0], [4.0, 1.0, 0.0]])
    F = emb.trial_features(v, A, B, 5)
    assert F.shape == (2, 2 * 4096)          # cue block + cue-pair block
    np.testing.assert_allclose(emb.trial_features(v, B, A, 5), F, atol=1e-12)
    perm = [2, 0, 1]
    np.testing.assert_allclose(emb.trial_features(v[perm], A[:, perm], B[:, perm], 5), F,
                               atol=1e-12)
    want = _exact_kernel(v, A[0], B[0], A[1], B[1], 5, 0.5)
    assert F[0] @ F[1] == pytest.approx(want, abs=0.03)
    # A bag kernel of a trial with itself is below 1: its cues differ.
    assert F[0] @ F[0] == pytest.approx(_exact_kernel(v, A[0], B[0], A[0], B[0], 5, 0.5),
                                        abs=0.03)


def test_random_design_matches_format():
    from scripts.design_space import random_design

    rng = np.random.default_rng(0)
    v, A, B = random_design(rng, n_experts=3, n_pairs=50, rating_max=10)
    assert v.shape == (3,) and A.shape == B.shape == (50, 3)
    assert v.min() >= 0.5 and v.max() <= 1.0
    assert A.min() >= 0 and max(A.max(), B.max()) <= 10
    assert set(np.unique(np.r_[A.ravel(), B.ravel()])) <= set(range(11))
    assert not np.any(np.all(A == B, axis=1))
    _, A1, B1 = random_design(rng, n_experts=4, n_pairs=200, rating_max=1)
    assert set(np.unique(np.r_[A1.ravel(), B1.ravel()])) == {0, 1}


def test_diversity_and_representativeness_closed_form():
    from scripts.design_space import diversity, mmd, representativeness

    F = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    # Pairs: (0,1) sqrt2, (0,2) sqrt2, (1,2) 0 -> mean 2 sqrt2 / 3.
    assert diversity(F) == pytest.approx(2 * np.sqrt(2) / 3)
    assert diversity(F[:1]) == 0.0
    mu_ref = np.array([0.5, 0.25])
    # Similarities 0.5, 0.25, 0.25.
    assert representativeness(F, mu_ref) == pytest.approx(np.mean(np.log([0.5, 0.25, 0.25])))
    assert mmd(F, mu_ref) == pytest.approx(np.hypot(1 / 3 - 0.5, 2 / 3 - 0.25))


def test_percentile_ranks_and_group_means():
    from scripts.design_space import group_means, percentile_rank

    np.testing.assert_allclose(percentile_rank(np.array([3.0, 1.0, 2.0, 2.0])),
                               [0.875, 0.125, 0.5, 0.5])
    df = pd.DataFrame({"group": ["a", "a", "b"], "x": [0.2, 0.4, 0.9], "y": [1.0, 0.0, 0.5]})
    g = group_means(df, ["x", "y"]).set_index("group")
    assert g.loc["a", "x"] == pytest.approx(0.3)
    assert g.loc["a", "x_ci"] == pytest.approx(1.96 * np.std([0.2, 0.4], ddof=1) / np.sqrt(2))
    assert g.loc["a", "n"] == 2
    assert np.isnan(g.loc["b", "x_ci"])


def test_main_end_to_end(tmp_path):
    from scripts.design_space import main
    from tests.test_compare_teams import _llm_run, _package

    pkg = _package(tmp_path / "teams_data_and_models")
    run = _llm_run(tmp_path / "runs")
    out = tmp_path / "out"
    assert main(["--package", str(pkg), "--out", str(out), "--runs", str(run),
                 "--n-random", "3", "--n-features", "64"]) == 0
    ex = pd.read_csv(out / "design_space_experiments.csv")
    assert set(ex.source) == {"team", "run", "random"}
    assert (ex.source == "random").sum() == (ex.source != "random").sum()
    assert ex.div_rank.between(0, 1).all() and ex.repr_rank.between(0, 1).all()
    groups = pd.read_csv(out / "design_space_groups.csv")
    assert {"AutoCog", "T1", "Random (matched)"} <= set(groups.group)
    for f in ("design_space_fig4.png", "design_space_map.png"):
        assert (out / f).is_file()

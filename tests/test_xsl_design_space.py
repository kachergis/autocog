"""Helpers of scripts/xsl/design_space.py (theory-neutral XSL design space)."""

import numpy as np

from scripts.xsl.design_space import (
    FEATURES,
    diversity,
    exploration,
    gram,
    item_features,
    mmd,
    mmd_matrix,
    random_like,
    referents,
)
from src.xsl.corpus import Condition, MAFCTest


def _cond(words, objects, test=None):
    return Condition(label="c", condition="c", train_words=tuple(map(tuple, words)),
                     train_objects=tuple(map(tuple, objects)), test=test)


def test_features_of_a_hand_built_design():
    # word 1 heard on trials 0 and 2, both times with object 1 and foil 3 (and word 3)
    c = _cond([[1, 3], [2], [1, 3]], [[1, 3], [2, 9], [1, 3]])
    X = item_features(c)
    f = dict(zip(FEATURES, X[0]))
    assert X.shape == (3, len(FEATURES))
    assert np.isclose(f["freq"], np.log1p(2) / np.log1p(20))
    assert np.isclose(f["ambiguity"], 0.5) and np.isclose(f["word_load"], 0.5)
    assert np.isclose(f["spurious"], 1.0)          # foil 3 always co-occurs
    assert np.isclose(f["cd"], 0.5)                # 1 distinct foil over 2 slots
    assert np.isclose(f["unclaimed"], 0.0)         # foil 3 is word 3's referent
    assert np.isclose(f["first"], 0) and np.isclose(f["last"], 1) and np.isclose(f["spacing"], 2 / 3)
    # word 2 is shown with object 9, which no word names; sorted pairing has no 9 -> unclaimed
    assert np.isclose(dict(zip(FEATURES, X[1]))["unclaimed"], 1.0)
    assert np.isclose(f["afc"], 1 - 1 / 4)         # no explicit test: all 4 objects


def test_explicit_test_sets_referent_and_afc():
    test = MAFCTest(words=("a",), objects=(("x", "y"),), correct=("x",))
    c = _cond([["a"], ["b"]], [["x", "y"], ["y"]], test)
    assert referents(c)["a"] == "x"
    f = dict(zip(FEATURES, item_features(c)[0]))
    assert np.isclose(f["afc"], 0.5) and np.isclose(f["spurious"], 1.0)


def test_random_like_keeps_the_format():
    rng = np.random.default_rng(0)
    words = [[i, (i + 1) % 6, (i + 2) % 6] for i in range(12)]
    c = _cond(words, [w + [10 + k] for k, w in enumerate(words)])
    r = random_like(c, rng)
    assert [len(w) for w in r.train_words] == [3] * 12
    assert [len(o) for o in r.train_objects] == [4] * 12
    for ws, os in zip(r.train_words, r.train_objects):
        assert len(set(ws)) == len(ws) and len(set(os)) == len(os)
        assert all(w in os for w in ws)            # each word's referent is on screen


def test_kernel_measures():
    s = 0.5
    X = np.array([[0.0, 0.0], [1.0, 0.0]])
    d = np.sqrt(2 - 2 * np.exp(-1 / (2 * s * s)))
    assert np.isclose(diversity(X, s), d)
    assert diversity(X[:1], s) == 0
    assert np.isclose(mmd(X, X, s), 0, atol=1e-7)
    assert np.allclose(np.diag(gram(X, X, s)), 1)
    D = mmd_matrix([X, X[:1], X[1:]], s)
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)
    assert np.isclose(D[1, 2], np.sqrt(2 - 2 * np.exp(-1 / (2 * s * s))))


def test_exploration():
    D = np.array([[0, 1, 4, 5], [1, 0, 3, 6], [4, 3, 0, 2], [5, 6, 2, 0]], float)
    groups = np.array(["a", "a", "b", "b"])
    order = np.array([np.nan, np.nan, 0, 1])
    e = exploration(D, groups, order, "x").set_index("group")
    assert e.loc["a", "spread"] == 1 and np.isnan(e.loc["a", "novelty_vs_earlier"])
    assert e.loc["b", "novelty_vs_earlier"] == 2        # the later b to the earlier b
    assert np.isclose(e.loc["a", "dist_to_nearest_other"], (4 + 3) / 2)

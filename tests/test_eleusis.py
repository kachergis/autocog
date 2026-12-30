"""Tests for the Eleusis pilot: rule language, learners, items, recovery.

Closed-form checks:

1. Rules: hand-worked cases; no two rules share an extension.
2. "Red" and "same colour" cannot be separated inside one run, but can by a
   new run from a black starter.
3. Posterior: odds between two rules follow the stated prior and likelihood.
4. `commit` and `average` likelihoods against a direct sum over rules.
5. Held-out score against explicit refitting.
6. The shipped items meet every design constraint.
7. Loopholes: rules outside the language that DeepSeek stated for the first
   "red" check fit that check and not the one that replaced it.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.eleusis.learners import (BIASES, Evidence, Grid, Item, RuleModel, SimilarityModel, answer,
                                  base_rate_held_out, held_out, posterior)
from src.eleusis.rules import RuleLanguage, _simple_rules, card, card_name, language, tile_name

C = lambda s: [card(x) for x in s.split()]  # noqa: E731


def test_card_names_round_trip():
    assert [card_name(i) for i in range(52)] == [card_name(card(card_name(i))) for i in range(52)]
    assert len({card_name(i) for i in range(52)}) == len({tile_name(i) for i in range(52)}) == 52
    assert tile_name(card("J♥")) == "size 11 striped triangle"


@pytest.mark.parametrize("probe, rules", [
    ("3♥", {"red"}), ("4♣", {"even"}), ("J♠", {"higher"}), ("8♠", {"even", "higher", "two higher"})])
def test_design_doc_example(probe, rules):
    lang, run = language(), C("2♥ 4♦ 6♥")
    named = ("red", "even", "higher", "two higher")
    assert all(lang.consistent(run)[lang.index(n)] for n in named)
    assert {n for n in named if lang.accepts[lang.index(n), run[-1], card(probe)]} == rules


def test_language_has_no_duplicate_or_empty_rules():
    lang = language()
    assert len({t.tobytes() for t in lang.accepts}) == len(lang)
    assert lang.accepts.any(axis=(1, 2)).all()
    assert lang.simple.sum() == 25 and "spades and black" not in lang.names


def test_static_rule_and_its_sequential_twin_need_a_new_run():
    lang = language()
    run = C("2♥ 9♦ 5♥ K♦")
    red, same = lang.index("red"), lang.index("same colour")
    ok = lang.consistent(run)
    assert ok[red] and ok[same]
    np.testing.assert_array_equal(lang.accepts[red, run[-1]], lang.accepts[same, run[-1]])
    assert lang.accepts[red, card("5♠"), card("8♥")] and not lang.accepts[same, card("5♠"), card("8♥")]
    # The starter is not judged, so a black starter already rules out "same colour".
    ok = lang.consistent(C("5♠ 9♦ 5♥ K♦"))
    assert ok[red] and not ok[same]


def test_rejected_card_excludes_rules_that_accept_it():
    lang = language()
    ok = lang.consistent(C("2♥ 4♦ 6♥"), C("8♠"))
    assert ok[lang.index("red")] and not ok[lang.index("even")] and not ok[lang.index("higher")]


ITEM = Item(run=tuple(C("2♥ 4♦ 6♥")), rejected=(), probes=tuple(C("3♥ 4♣ J♠ 8♠")),
            new_starter=card("9♣"), new_probes=tuple(C("7♦ K♣")))


def test_posterior_odds_closed_form():
    lang, ev = language(), Evidence.of(ITEM)
    at = {lang.names[h]: i for i, h in enumerate(ev.fits)}
    b = dict(simplicity=1.3, sequential=0.7, narrowness=0.4, suit=-0.9)
    lp = np.log(posterior(ev, [b[k] for k in BIASES]))
    # red: 26 cards both times. higher: 44 after a 2, 36 after a 4.
    want = -0.4 * 2 * np.log(26) - 0.9 - (-0.4 * (np.log(44) + np.log(36)) + 0.7)
    assert lp[at["red"]] - lp[at["higher"]] == pytest.approx(want)
    # A pair pays one simplicity unit and averages its parts' features.
    want = -1.3 + 0.35 - 0.45 - 0.4 * (np.log(22) + np.log(18)) - (-0.9 - 0.8 * np.log(26))
    assert lp[at["red and higher"]] - lp[at["red"]] == pytest.approx(want)


@pytest.mark.parametrize("mode", ["average", "commit"])
def test_likelihood_against_direct_sum(mode):
    grid = Grid(axes={"simplicity": (1.0,), "sequential": (0.5,), "narrowness": (1.0,), "suit": (0.0,)},
                errors=(0.1,))
    y, ev = np.array([1, 0, 0, 1, 1, 0]), Evidence.of(ITEM)
    p = posterior(ev, [1.0, 0.5, 1.0, 0.0])
    q = 0.1 + 0.8 * ev.votes
    lik = lambda q: np.prod([a if t else 1 - a for a, t in zip(q, y)])  # noqa: E731
    want = np.log(sum(w * lik(r) for w, r in zip(p, q))) if mode == "commit" else np.log(lik(p @ q))
    assert RuleModel([ITEM], mode, grid).loglik([y])[0, 0, 0] == pytest.approx(want)


def test_simulated_answers_match_the_vote():
    ev, rng, b = Evidence.of(ITEM), np.random.default_rng(0), [2.0, 0.0, 0.5, 0.0]
    vote = 0.05 + 0.9 * (posterior(ev, b) @ ev.votes)
    for mode in ("average", "commit"):  # same average rate, different consistency
        got = np.mean([answer(ev, b, mode, 0.05, rng) for _ in range(4000)], axis=0)
        np.testing.assert_allclose(got, vote, atol=0.035)


def test_held_out_matches_refitting():
    ll = np.log(np.random.default_rng(0).uniform(0.05, 0.95, (4, 2, 3)))
    want = 0.0
    for i in range(4):
        w = np.exp(np.delete(ll, i, 0).sum(0))
        want += np.log((w / w.sum() * np.exp(ll[i])).sum()) / 4
    assert held_out(ll) == pytest.approx(want)
    # Two sequences of all-accept: rate (4 + 1) / (4 + 2) from the other one.
    assert base_rate_held_out([np.ones(4), np.ones(4)]) == pytest.approx(4 * np.log(5 / 6))


def test_similarity_model_prefers_lookalikes():
    m = SimilarityModel([ITEM])
    near, far = m.p[0][:, 0], m.p[0][:, 5]  # 3♥ resembles 4♦ 6♥; K♣ does not
    assert (near >= far).all()


def test_language_is_rebuilt_identically():
    a, b = RuleLanguage(_simple_rules()), language()
    assert a.names == b.names
    np.testing.assert_array_equal(a.accepts, b.accepts)


# --- items -----------------------------------------------------------------


def test_problems_flags_inseparable_twins():
    from src.eleusis.items import problems
    # All red from a red starter, and the "new run" starter is red too: no
    # probe can tell "red" from "same colour".
    bad = Item(tuple(C("8♥ 10♦ 9♥ J♥")), (card("J♣"),), tuple(C("A♥ 2♠ 3♥ 3♣ 4♥")), card("5♥"),
               tuple(C("6♥ 7♠ 7♥")))
    assert "two simple rules give the same answers to every probe" in problems(bad)
    good = Item(bad.run, bad.rejected, bad.probes, card("5♠"), bad.new_probes)
    assert "two simple rules give the same answers to every probe" not in problems(good)


def test_problems_flags_near_duplicate_probes():
    from src.eleusis.items import problems
    # After K♦ nothing is higher, so red probes all look alike.
    it = Item(tuple(C("3♠ 6♥ 8♥ K♦")), (), tuple(C("A♥ 2♥ 3♥ 4♥ 5♥")), card("3♣"), tuple(C("4♠ 5♠ 6♠")))
    assert "more than two probes are near-duplicates" in problems(it)


def test_vectorised_set_score_counts_the_same_problems():
    from src.eleusis.items import _set_scores, candidates, choose_set, information, set_problems, _logdet
    from src.eleusis import items as I
    pool = candidates(0, 60)
    chosen = choose_set(pool, 12)
    lang = language()
    rule = np.zeros(len(lang), int)
    fam = np.zeros(len(I.FAMILIES), int)
    for it in chosen:
        hs = I.fitting_simple(it)
        rule[hs] += 1
        fam += [any(lang.parts[h][0].family == f for h in hs) for f in I.FAMILIES]
    M, rej = sum(information(i) for i in chosen), sum(bool(i.rejected) for i in chosen)
    sigs = [tuple(I.fitting_simple(i)) for i in chosen]
    sets = np.array([sigs.count(k) for k in dict.fromkeys(sigs)])
    got = _set_scores(M, fam, rule[lang.simple], np.array(rej), sets, 12)
    assert got == pytest.approx(_logdet(M) - 3 * len(set_problems(chosen)))


def test_attention_check_has_one_fitting_rule():
    from src.eleusis.items import attention_check, problems
    for name in ("red", "higher"):
        it = attention_check(name, 0)
        assert problems(it, check=True) == []
        assert np.flatnonzero(language().consistent(list(it.run))).tolist() == [language().index(name)]
    with pytest.raises(ValueError):  # always fits "other suit" too
        attention_check("other colour", 0, tries=50)


def _outside_rules(run):
    """Which rules outside the language accept every card after the starter?
    They are DeepSeek's answers to the first "red" check, coded directly."""
    from src.eleusis.rules import RANK, SUIT
    r, s = RANK[run], SUIT[run]
    up, even, heart = r[1:] > r[:-1], r[1:] % 2 == 0, s[1:] == 1
    down_first = np.arange(len(up)) % 2 == 1
    return {"alternates lower and higher": bool((up == down_first).all() or (up != down_first).all()),
            "suit follows parity": bool((even == heart).all() or (even != heart).all()),
            "odd or a diamond": bool((~even | ~heart).all()),
            "even only when lower": bool((~even | ~up).all()),
            "suit follows a rank cut-off": any(bool(((r[1:] <= k) == heart).all() or ((r[1:] > k) == heart).all())
                                              for k in range(1, 13))}


def test_loopholes_by_hand():
    from src.eleusis.items import loopholes
    probes = dict(rejected=(), probes=(), new_starter=card("2♠"), new_probes=())
    # Lower, higher, lower, ... and the only even card is the only diamond.
    old = loopholes(Item(tuple(C("6♣ 4♦ K♥ 7♥ 9♥ A♥ 3♥")), **probes))
    assert {"heart / even", "even / higher", "higher / odd position"} <= set(old)
    # Every pair of features takes all four combinations here.
    crossed = Item(tuple(C("8♣ 10♥ 6♦ J♦ 10♦ 5♥ 7♥")), **probes)
    assert loopholes(crossed) == []
    # An accepted probe outside the ranks shown (5 to J), or nearer to the
    # last card than any step shown, invites "but not that one".
    for start, new in (("9♠", "A♥"), ("9♠", "9♥")):
        it = Item(crossed.run, (), (), card(start), (card(new),))
        assert loopholes(it) == [f"{new} is unlike the cards shown"]
    assert loopholes(Item(crossed.run, (), (), card("9♠"), tuple(C("8♥ A♠")))) == []


def test_new_red_check_closes_the_old_ones_loopholes():
    from src.eleusis.items import ITEMS_PATH, attention_check, load, loopholes
    (old_tests, old), (tests, new) = load(ITEMS_PATH.with_name("items_v1.json")), load()
    assert tests == old_tests and new[1] == old[1]  # only "red" was replaced
    assert [c.label for c in new] == [c.label for c in old]
    fitted = {name for name, fits in _outside_rules(list(old[0].run)).items() if fits}
    assert fitted == {"alternates lower and higher", "suit follows parity", "odd or a diamond", "even only when lower"}
    assert not any(_outside_rules(list(new[0].run)).values())
    assert loopholes(old[0]) and loopholes(new[0]) == []
    assert attention_check("red", 0, crossed=True) == new[0]  # as build_items.py makes it


def test_shipped_items_meet_every_rule():
    from src.eleusis.items import from_dict, load, problems, set_problems, to_dict
    test, checks = load()
    assert (len(test), len(checks)) == (12, 2)
    assert all(len(i.pairs[0]) == 8 for i in test + checks)
    assert [problems(i) for i in test] == [[]] * 12 and set_problems(test) == []
    assert [problems(i, check=True) for i in checks] == [[], []]
    assert [from_dict(to_dict(i)) for i in test] == test


# --- recovery --------------------------------------------------------------


def test_estimates_recover_an_extreme_learner():
    from src.eleusis.items import load
    items, rng = load()[0], np.random.default_rng(0)
    model = RuleModel(items, "average")
    for want in ([4.5, -2.5, 0.5, 0.0], [4.5, 2.5, 0.5, 0.0]):
        ys = [[answer(Evidence.of(i), want, "average", 0.02, rng) for i in items] for _ in range(10)]
        est = model.estimate(sum(model.loglik(y).sum(0) for y in ys))
        assert est["sequential"][0] == pytest.approx(want[1], abs=0.6)
        assert est["sequential"][1] - 0.4 <= want[1] <= est["sequential"][2] + 0.4


def test_interval_spreads_mass_over_grid_cells():
    grid = Grid(axes={"simplicity": (0.0, 1.0, 2.0), "sequential": (0.0,), "narrowness": (0.0,), "suit": (0.0,)},
                errors=(0.1,))
    est = RuleModel([ITEM], "average", grid).estimate(np.log([[0.25, 0.5, 0.25]]))
    # Cells [0, .5], [.5, 1.5], [1.5, 2]: the 5% point is a fifth into the first.
    assert est["simplicity"] == pytest.approx((1.0, 0.1, 1.9))


def test_recovery_main_end_to_end(tmp_path):
    import pandas as pd
    from scripts.eleusis.recovery import BIASES as B, MATCHED, MISMATCHED, main
    assert main(["--out", str(tmp_path), "--n", "4", "--n-power", "4", "--workers", "2"]) == 0
    fits = pd.read_csv(tmp_path / "fits.csv").set_index("kind")
    assert set(fits.index) == set(MATCHED + MISMATCHED)
    np.testing.assert_allclose(fits.filter(like="wins_").sum(axis=1), 1)
    assert len(pd.read_csv(tmp_path / "recovery.csv")) == len(B) * 5
    assert len(pd.read_csv(tmp_path / "power.csv")) == len(B) * 4

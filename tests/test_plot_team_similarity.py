"""Tests for `scripts/correct_teams_package.py` and
`scripts/plot_team_similarity.py` (paper figure on the teams package).

1. Refiling: AutoCog's trials come from the corrected table; everything
   else is the original package; the source is not written to.
2. Discrimination differences and their profile means, closed form.
3. Spread and nearest-human-team distance, closed form.
4. Size control: thinning leaves the reference team alone, does nothing
   when an experiment's pairs are identical, and is seeded.
5. Anonymous team numbers follow Figure 6 (sorted source ids).
6. The figure is written from a small synthetic analysis.
"""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest


def _trials(path):
    rows = [("1", "round_000_obs_00", "[5,4]", "[3,3]", "[0.9,0.6]", "0"),
            ("1", "round_000_obs_00", "[5,4]", "[3,3]", "[0.9,0.6]", "1"),
            ("2", "round_001_obs_01", "[1,2]", "[2,1]", "[0.8,0.7]", "1")]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "experiment", "option_a", "option_b", "validities", "choice"])
        w.writerows(rows)
    return path


def test_corrected_package_replaces_only_autocog_data(tmp_path):
    from scripts.compare_teams import discover_teams, load_experiments
    from scripts.correct_teams_package import corrected_package
    from tests.test_compare_teams import _package

    src = _package(tmp_path / "pkg")
    before = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
    dst = corrected_package(src, _trials(tmp_path / "t.csv"), tmp_path / "fixed")
    assert discover_teams(dst) == ["AutoCog", "T1"]
    ex = load_experiments(dst, ["AutoCog", "T1"])
    ac = [e for e in ex if e.team == "AutoCog"]
    assert [e.exp_id for e in ac] == ["AutoCog/r00/exp_00", "AutoCog/r01/exp_01"]
    assert (ac[0].n.tolist(), ac[0].kB.tolist(), ac[0].n_subjects) == ([2], [1], 1)
    np.testing.assert_allclose(ac[1].validities, [0.8, 0.7])
    old = [e for e in load_experiments(src, ["T1"])]
    assert [e.exp_id for e in ex if e.team == "T1"] == [e.exp_id for e in old]
    assert before == {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        corrected_package(src, tmp_path / "t.csv", tmp_path / "fixed")


def test_pair_differences_closed_form():
    from scripts.plot_team_similarity import pair_differences

    P = np.array([[0.1, 0.9], [0.4, 0.5], [0.1, 0.1]])
    np.testing.assert_allclose(pair_differences(P, [0, 1, 2]),
                               [[0.3, 0.0, 0.3], [0.4, 0.8, 0.4]])


def test_spread_and_nearest_closed_form():
    from scripts.plot_team_similarity import spread_and_nearest

    X = np.array([[0.0], [2.0], [5.0], [6.0], [9.0]])
    teams = np.array(["AutoCog", "AutoCog", "a", "a", "b"])
    s = spread_and_nearest(X, teams, reference="AutoCog")
    assert s["AutoCog"] == pytest.approx((2.0, (5 + 3) / 2))    # to a's 5
    assert s["a"] == pytest.approx((1.0, (4 + 3) / 2))          # to b, never to AutoCog
    assert np.isnan(s["b"][0]) and s["b"][1] == pytest.approx(3.0)


def test_size_control():
    from scripts.plot_team_similarity import size_control

    rng = np.random.default_rng(0)
    teams = np.array(["AutoCog", "AutoCog", "a", "a", "b"])
    same = [np.full((n, 2), v) for n, v in ((3, 0.0), (4, 1.0), (50, 2.0), (50, 4.0), (50, 5.0))]
    d = size_control(same, teams, reference="AutoCog", n_rep=20, seed=0).set_index("team")
    for c in ("spread", "nearest"):
        for s in ("", "_lo", "_hi"):
            np.testing.assert_allclose(d[c + s], d[c + "_full"])

    noisy = [rng.random((n, 2)) for n in (3, 4, 50, 50, 50)]
    d1 = size_control(noisy, teams, reference="AutoCog", n_rep=50, seed=1).set_index("team")
    d2 = size_control(noisy, teams, reference="AutoCog", n_rep=50, seed=1).set_index("team")
    pd.testing.assert_frame_equal(d1, d2)
    assert d1.loc["AutoCog", "spread"] == pytest.approx(d1.loc["AutoCog", "spread_full"])
    assert d1.loc["a", "spread"] > d1.loc["a", "spread_full"]   # small designs scatter more
    assert d1.loc["a", "spread_lo"] <= d1.loc["a", "spread"] <= d1.loc["a", "spread_hi"]


def _model_files(root, sources):
    for team, text in sources.items():
        (root / team / "model").mkdir(parents=True)
        (root / team / "model" / "final_model.py").write_text(text)
    return root


def test_team_numbers_follow_model_file_hash(tmp_path):
    """SHA-256 of "abc" is ba78.., of "a" ca97.., of "" e3b0..: the reverse
    of the id order here, so the ids cannot be setting the numbers."""
    from scripts.plot_team_similarity import team_labels

    pkg = _model_files(tmp_path, {"Aa": "", "b1": "a", "c2": "abc"})
    assert team_labels(["AutoCog", "b1", "Aa", "c2", "b1"], pkg) == {
        "AutoCog": "AutoCog", "c2": "Team 1", "b1": "Team 2", "Aa": "Team 3"}


def test_team_numbers_need_every_model_file(tmp_path):
    from scripts.plot_team_similarity import team_labels

    with pytest.raises(FileNotFoundError):
        team_labels(["AutoCog", "Aa", "b1"], _model_files(tmp_path, {"Aa": ""}))


def _analysis(out):
    """A compare_teams-style output folder with 3 teams and AutoCog's lineage."""
    out.mkdir()
    rng = np.random.default_rng(0)
    ids = ["final/AutoCog", "final/T1", "final/T2"] + [f"autocog/pi_{i}" for i in range(1, 8)]
    teams = ["AutoCog"] * 3 + ["T1"] * 4 + ["T2"] * 5
    exp_ids = [f"{t}/r{i % 3:02d}/exp_{i:02d}" for i, t in enumerate(teams)]
    P = {f"e{i}": rng.random((len(ids), 5 if t == "AutoCog" else 20)) for i, t in enumerate(teams)}
    np.savez_compressed(out / "predictions_fit.npz", ids=np.array(ids),
                        exp_ids=np.array(exp_ids), **P)
    X = rng.random((len(ids), 3))
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    pd.DataFrame(D, index=ids, columns=ids).to_csv(out / "theory_distances_fit.csv")
    pd.DataFrame({"killed": ["autocog/pi_1", "autocog/pi_2", "autocog/pi_4", "autocog/pi_5",
                             "autocog/pi_3"],
                  "replacement": [f"autocog/pi_{i}" for i in (3, 4, 5, 6, 7)]}
                 ).to_csv(out / "autocog_revisions.csv", index=False)
    return out


def test_main_writes_figure_and_anonymous_table(tmp_path):
    from scripts.plot_team_similarity import main

    a = _analysis(tmp_path / "analysis")
    pkg = _model_files(tmp_path / "pkg", {"T1": "a", "T2": "abc"})       # T2 is Team 1
    assert main(["--analysis", str(a), "--package", str(pkg), "--out", str(tmp_path / "fig"),
                 "--n-rep", "5"]) == 0
    for s in (".pdf", ".png", ".svg"):
        assert (tmp_path / "fig" / f"FigureModelSimilarity{s}").stat().st_size > 1000
    t = pd.read_csv(tmp_path / "fig" / "team_similarity_exploration.csv")
    assert t.set_index("team").n_experiments.to_dict() == {"AutoCog": 3, "Team 1": 5, "Team 2": 4}
    svg = (tmp_path / "fig" / "FigureModelSimilarity.svg").read_text()
    assert "T1" not in svg and "Team 1" in svg


def test_si_figures(tmp_path):
    """The theory-neutral figure from a small package, and the LLM figure."""
    from scripts.compare_teams import load_experiments
    from scripts.plot_team_similarity import draw_llms, draw_neutral, neutral_features, size_control
    from tests.test_compare_teams import _package

    pkg = _package(tmp_path / "pkg")
    ids = [e.exp_id for e in load_experiments(pkg, ["AutoCog", "T1"])]
    F = neutral_features(pkg, ids[::-1])                  # follows the ids asked for
    assert [len(f) for f in F][::-1] == [len(e.n) for e in load_experiments(pkg, ["AutoCog", "T1"])]

    labels = {"AutoCog": "AutoCog", "T1": "Team 1", "T2": "Team 2"}
    rng = np.random.default_rng(0)
    teams = np.array(["AutoCog"] * 3 + ["T1"] * 4 + ["T2"] * 4)
    feats = [rng.random((6, 8)) for _ in teams]
    design = pd.DataFrame({"group": list(teams) + ["Random (matched)"] * 3 + ["GPT-5.6"],
                           "div_rank": rng.random(15), "repr_rank": rng.random(15)})
    a = {"teams": teams, "rounds": np.arange(11) % 5}
    table = size_control(feats, teams, n_rep=3)
    table["team"] = table.team.map(labels)
    draw_neutral(a, design, feats, table, labels, tmp_path / "FigureSNeutral")
    svg = (tmp_path / "FigureSNeutral.svg").read_text()
    assert "Random" in svg and "GPT-5.6" not in svg and "T1" not in svg

    m = ["final/AutoCog", "final/T1", "final/T2", "autocog/pi_1",
         "llm/gpt-5.6-sol/single_cue/run1/pi_9", "llm/claude-opus-5/ttb+wadd/run1/pi_3"]
    X = rng.random((6, 3))
    pd.DataFrame(np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)), m, m).to_csv(
        tmp_path / "theory_distances_fit_runs.csv")
    d = pd.DataFrame(rng.random((8, 4)), columns=["disc_AutoCog|T1", "disc_AutoCog|T2",
                                                  "disc_T1|T2", "disc_T1|pi_1"])
    d.insert(0, "exp_id", ["AutoCog/r00/e", "T1/r00/e", "T2/r00/e", "T2/r01/e"] + list("abcd"))
    d.insert(1, "source", ["team"] * 4 + ["run"] * 4)
    d.insert(2, "llm", [None] * 4 + ["gpt-5.6-sol"] * 2 + ["claude-opus-5"] * 2)
    d.insert(3, "family", [None] * 4 + ["single_cue"] * 4)
    d.to_csv(tmp_path / "run_designs.csv", index=False)
    info = draw_llms(tmp_path, labels, tmp_path / "FigureSLLMs")
    cols = ["disc_AutoCog|T1", "disc_AutoCog|T2", "disc_T1|T2"]      # finals only, no seed
    E = np.sqrt(((d[cols].to_numpy()[4:6, None] - d[cols].to_numpy()[None, 1:4]) ** 2).sum(-1))
    assert info["nearest_team_exp"]["GPT-5.6"] == pytest.approx(np.median(E.min(1)))

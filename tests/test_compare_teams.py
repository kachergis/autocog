"""Tests for `scripts/compare_teams.py`.

Closed-form checks on a small hand-built teams package:

1. Rating vectors parse in both spellings ("[5 4 1 1]" and "[5, 4]").
2. Loading experiments: repeated pairs are pooled into trial and B-choice
   counts, subjects counted, rating scale read from the design (or taken
   from the largest rating), experiments without data skipped.
3. Team final models: PARAMS split into free ranges, fixed values and
   mixtures; a mixture's prediction is the mean over its values.
4. AutoCog lineage: alive, killed and replacement per round; seeds are
   generation 0.
5. Design features on a two-pair design.
6. Experiment weights: teams equal, experiments equal within a team; the
   weighted RMS distance.
7. Maximum likelihood recovers a known softmax slope.
8. Team exploration: spread, novelty, distance to other teams.
9. Revision rows: per-trial NLL of killed, kept and new theories.
10. Data summary: sessions, trials, unique pairs, recruited vs kept.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

# ---------------------------------------------------------------------------
# A tiny package: AutoCog (1 round, 1 experiment) and team "T1" (2 rounds).
# ---------------------------------------------------------------------------

_SOFTMAX_MODEL = '''
import numpy as np
from scipy.special import expit
NAME = "Team T1: weighted sum"
PARAMS = {"beta": (0.0, 5.0), "shift": (0.0, 0.0), "eps": 0.0, "k": [1, 3]}
def predict(params, A, B, validities):
    d = (B - A) @ validities
    return expit(params["beta"] * d * params["k"] + params["shift"])
'''

_TALLY = {
    "description": "Tallying.",
    "predict_source": (
        "import numpy as np\n"
        "def predict(parameters, stimulus, history):\n"
        "    a, b = np.asarray(stimulus, dtype=float)\n"
        "    s = parameters['beta'] * (np.sum(b > a) - np.sum(a > b))\n"
        "    pb = 1 / (1 + np.exp(-s))\n"
        "    return np.array([1 - pb, pb])\n"),
    "policy_source": "import numpy as np\ndef policy(p):\n    return int(np.argmax(p))\n",
    "parameters": {"beta": "[0.1, 20.0]"},
}


def _write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _package(root: Path) -> Path:
    # AutoCog: data.txt rows (participant, choice, stimulus_0/1, validities).
    rows = [",participant,task,trial,choice,reward,stimulus_0,stimulus_1,validities"]
    for i, (sub, ch, a, b) in enumerate([(0, 1, "[5 4]", "[3 3]"), (0, 0, "[5 4]", "[3 3]"),
                                         (1, 1, "[5 4]", "[3 3]"), (1, 1, "[1 2]", "[2 1]")]):
        rows.append(f"{i},{sub},0,{i},{ch},0,{a},{b},[0.9 0.6]")
    _write(root / "AutoCog/data/round_00/experiments/exp_00/data.txt", "\n".join(rows) + "\n")
    _write(root / "AutoCog/model/final_model.py", _SOFTMAX_MODEL.replace("T1", "AutoCog"))
    th = root / "AutoCog/original/theories"
    for r, (alive, killed, repl) in enumerate([(["pi_1", "pi_2"], "pi_1", "pi_3"),
                                               (["pi_3", "pi_2"], "pi_2", "pi_4")]):
        _write(th / f"round_{r:03d}/theories.json", json.dumps({
            "round_idx": r,
            "starting_theories": [{"label": a, "killed": a == killed, "theory": _TALLY} for a in alive],
            "replacement": {"label": repl, "theory": _TALLY}}))

    # T1: data.csv rows (subject_id, ratings, response a/b, validities).
    hdr = "subject_id,option_a_ratings,option_b_ratings,response,validities\n"
    _write(root / "T1/data/round_01/experiments/exp_01/data.csv",
           hdr + '0,"[8, 8]","[2, 2]",a,"[0.9, 0.5]"\n'
                 '0,"[8, 8]","[2, 2]",b,"[0.9, 0.5]"\n'
                 '1,"[2, 8]","[8, 2]",b,"[0.9, 0.5]"\n')
    _write(root / "T1/data/round_01/experiments/exp_01/design_only.json",
           json.dumps({"rating_max": 10, "paradigm": "cardinal"}))
    _write(root / "T1/data/round_01/experiments/exp_01/participant_report.csv",
           "subject_code,kept,drop_reason\nS1,true,\nS2,true,\nS3,false,surplus\nS4,false,high_blur\n")
    _write(root / "T1/data/round_02/experiments/exp_02/data.csv",
           hdr + '0,"[1, 2, 3]","[3, 2, 1]",b,"[0.8, 0.7, 0.6]"\n')
    # A designed experiment that never ran.
    _write(root / "T1/data/round_02/experiments/exp_03/design_only.json", "{}")
    _write(root / "T1/model/final_model.py", _SOFTMAX_MODEL)
    return root


@pytest.fixture
def pkg(tmp_path):
    return _package(tmp_path / "teams_data_and_models")


# ---------------------------------------------------------------------------
# 1-2. Parsing and loading experiments.
# ---------------------------------------------------------------------------


def test_parse_ratings_both_spellings():
    from scripts.compare_teams import parse_vector

    assert parse_vector("[5 4 1 1]") == [5, 4, 1, 1]
    assert parse_vector("[5, 4]") == [5, 4]
    assert parse_vector(" [0.95 0.85] ") == [0.95, 0.85]


def test_discover_teams_puts_autocog_first(pkg):
    from scripts.compare_teams import discover_teams

    assert discover_teams(pkg) == ["AutoCog", "T1"]


def test_load_experiments_pools_pairs_and_counts(pkg):
    from scripts.compare_teams import load_experiments

    ex = load_experiments(pkg, ["AutoCog", "T1"])
    assert [e.exp_id for e in ex] == ["AutoCog/r00/exp_00", "T1/r01/exp_01", "T1/r02/exp_02"]

    ac = ex[0]
    np.testing.assert_allclose(ac.validities, [0.9, 0.6])
    np.testing.assert_allclose(ac.A, [[5, 4], [1, 2]])
    np.testing.assert_allclose(ac.n, [3, 1])
    np.testing.assert_allclose(ac.kB, [2, 1])
    assert ac.n_subjects == 2
    assert ac.rating_max == 5          # no design file: largest rating

    t1 = ex[1]
    np.testing.assert_allclose(t1.n, [2, 1])
    np.testing.assert_allclose(t1.kB, [1, 1])   # response "b" = chose B
    assert t1.rating_max == 10                  # from design_only.json
    assert (t1.team, t1.round, t1.n_subjects) == ("T1", 1, 2)


# ---------------------------------------------------------------------------
# 3-4. Models.
# ---------------------------------------------------------------------------


def test_load_finals_splits_params_and_averages_mixture(pkg):
    from scripts.compare_teams import load_experiments, load_finals

    m = {x.model_id: x for x in load_finals(pkg, ["AutoCog", "T1"])}["final/T1"]
    assert m.cont == {"beta": (0.0, 5.0)}
    assert m.fixed == {"shift": 0.0, "eps": 0.0}
    assert m.mixture == {"k": [1, 3]}
    assert m.label == "Team T1: weighted sum"

    e = load_experiments(pkg, ["T1"])[0]
    d = (e.B - e.A) @ e.validities
    want = (expit(0.5 * d * 1) + expit(0.5 * d * 3)) / 2
    np.testing.assert_allclose(m.predict({"beta": 0.5}, e), want)


def test_load_autocog_lineage_and_generations(pkg):
    from scripts.compare_teams import load_autocog, load_experiments

    models, lineage = load_autocog(pkg)
    assert [m.label for m in models] == ["pi_1", "pi_2", "pi_3", "pi_4"]
    assert [m.generation for m in models] == [0, 0, 1, 2]
    assert lineage[1] == {"round": 1, "alive": ["pi_3", "pi_2"], "killed": "pi_2",
                          "survivor": "pi_3", "replacement": "pi_4"}
    assert models[0].cont == {"beta": (0.1, 20.0)}

    e = load_experiments(pkg, ["AutoCog"])[0]
    # Pairs (5,4) vs (3,3): A wins both -> tally -2; (1,2) vs (2,1): 0.
    np.testing.assert_allclose(models[0].predict({"beta": 1.0}, e), [expit(-2.0), 0.5])


# ---------------------------------------------------------------------------
# 5-6. Features, weights, distances.
# ---------------------------------------------------------------------------


def test_design_features_closed_form():
    from scripts.compare_teams import TeamExperiment, design_features

    # Validities (0.9, 0.2). Pair 1: B wins cue 1 by 1, loses cue 2 by 3:
    #   TTB -> B, WADD 0.9 - 0.6 = 0.3 -> B, equal sum -2 -> A, tally 0 -> tie.
    # Pair 2: B wins both: everyone -> B.
    e = TeamExperiment("x", "T", 1, np.array([0.9, 0.2]),
                       A=np.array([[4.0, 5.0], [1.0, 1.0]]), B=np.array([[5.0, 2.0], [2.0, 3.0]]),
                       n=np.array([3.0, 1.0]), kB=np.array([1.0, 1.0]), rating_max=5, n_subjects=2)
    f = design_features(e)
    assert f["n_experts"] == 2 and f["n_pairs"] == 2
    assert f["trials_per_pair"] == pytest.approx(2.0)
    assert f["validity_range"] == pytest.approx(0.7)
    assert f["mean_abs_diff"] == pytest.approx((1 + 3 + 1 + 2) / 4 / 5)
    assert f["ttb_vs_wadd"] == 0.0
    assert f["wadd_vs_equal"] == pytest.approx(0.5)
    assert f["tally_vs_equal"] == pytest.approx(0.5)
    assert f["equal_sum_ties"] == 0.0
    assert f["ab_imbalance"] == pytest.approx(1.0)


def test_experiment_weights_and_weighted_rms():
    from scripts.compare_teams import experiment_weights, weighted_rms

    w = experiment_weights(["A", "B", "B", "B"])
    np.testing.assert_allclose(w, [0.5, 1 / 6, 1 / 6, 1 / 6])
    Pa = [np.array([0.0, 0.0]), np.zeros(1), np.zeros(1), np.zeros(1)]
    Pb = [np.array([1.0, 1.0]), np.zeros(1), np.zeros(1), np.array([np.nan])]
    # Team A's experiment differs by 1 everywhere; B's by 0 (NaN ignored).
    assert weighted_rms(Pa, Pb, w) == pytest.approx(np.sqrt(0.5))


# ---------------------------------------------------------------------------
# 7. Fitting.
# ---------------------------------------------------------------------------


def test_fit_model_recovers_softmax_slope(pkg):
    from scripts.compare_teams import TeamExperiment, fit_model, load_finals

    m = {x.model_id: x for x in load_finals(pkg, ["T1"])}["final/T1"]
    m.mixture = {}                         # plain softmax on the weighted difference
    m.fixed["k"] = 1
    v = np.array([1.0, 0.0])
    A = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    B = np.array([[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0]])
    true = 1.3
    n = np.array([1e4, 1e4, 1e4])
    kB = n * expit(true * (B - A) @ v)     # choice proportions exactly at the truth
    e = TeamExperiment("x", "T1", 1, v, A, B, n, kB, 10, 1)
    fit = fit_model(m, [e], n_random=20, seed=0)
    assert fit["params"]["beta"] == pytest.approx(true, abs=1e-2)
    assert fit["n_obs"] == 30000 and fit["n_free"] == 1


# ---------------------------------------------------------------------------
# 8-10. Exploration, revisions, data summary.
# ---------------------------------------------------------------------------


def test_team_exploration_closed_form():
    from scripts.compare_teams import team_exploration

    # Experiments 0-2 belong to team X (rounds 0, 0, 1); 3 to team Y.
    D = np.array([[0, 1, 4, 2],
                  [1, 0, 3, 5],
                  [4, 3, 0, 6],
                  [2, 5, 6, 0]], dtype=float)
    rows = team_exploration(D, np.array(["X", "X", "X", "Y"]), np.array([0, 0, 1, 0]), ["X", "Y"])
    x = rows.set_index("team").loc["X"]
    assert x["within_team_spread"] == pytest.approx((1 + 4 + 3) / 3)
    assert x["novelty_vs_earlier_rounds"] == pytest.approx(3.0)
    assert x["dist_to_nearest_other_team"] == pytest.approx((2 + 5 + 6) / 3)
    assert np.isnan(rows.set_index("team").loc["Y", "within_team_spread"])


def test_revision_rows_per_trial_nll():
    from scripts.compare_teams import TeamExperiment, revision_rows

    e = TeamExperiment("x", "AutoCog", 0, np.array([1.0]), np.zeros((1, 1)), np.ones((1, 1)),
                       n=np.array([4.0]), kB=np.array([2.0]), rating_max=1, n_subjects=1)
    ids = ["autocog/pi_1", "autocog/pi_2", "autocog/pi_3"]
    P = {"autocog/pi_1": [np.array([0.5])], "autocog/pi_2": [np.array([0.9])],
         "autocog/pi_3": [np.array([0.5])]}
    D = np.array([[0, 0.4, 0], [0.4, 0, 0.4], [0, 0.4, 0]])
    lineage = [{"round": 0, "alive": ["pi_1", "pi_2"], "killed": "pi_2",
                "survivor": "pi_1", "replacement": "pi_3"}]
    r = revision_rows(lineage, P, [e], D, ids).iloc[0]
    assert r["step"] == pytest.approx(0.4)
    assert r["nll_all_killed"] == pytest.approx(-(np.log(0.9) + np.log(0.1)) / 2)
    assert r["nll_all_survivor"] == pytest.approx(np.log(2))
    assert r["nll_autocog_new"] == pytest.approx(np.log(2))


def test_data_summary_counts(pkg):
    from scripts.compare_teams import data_summary, load_experiments

    teams = ["AutoCog", "T1"]
    s = data_summary(pkg, load_experiments(pkg, teams), teams).set_index("team")
    t1 = s.loc["T1"]
    assert (t1["data_rounds"], t1["experiment_dirs"], t1["experiments_with_data"]) == (2, 3, 2)
    assert (t1["sessions_kept"], t1["trials"], t1["unique_pairs"]) == (3, 4, 3)
    assert (t1["recruited"], t1["dropped_surplus"], t1["dropped_quality"]) == (4, 1, 1)
    assert (t1["min_experts"], t1["max_experts"]) == (2, 3)
    assert np.isnan(s.loc["AutoCog", "recruited"])


def test_lapse_variant_mixes_toward_half(pkg):
    from scripts.compare_teams import lapse_variant, load_experiments, load_finals

    m = {x.model_id: x for x in load_finals(pkg, ["T1"])}["final/T1"]
    lv = lapse_variant(m)
    assert lv.model_id == "final/T1+lapse" and lv.cont == {"lapse_eps": (0.0, 1.0)}
    e = load_experiments(pkg, ["T1"])[0]
    p = m.predict({"beta": 0.5}, e)
    np.testing.assert_allclose(lv.predict({"beta": 0.5, "lapse_eps": 0.4}, e), 0.6 * p + 0.2)


def test_resolve_package_extracts_zip_once(pkg, tmp_path):
    import shutil

    from scripts.compare_teams import discover_teams, resolve_package

    z = shutil.make_archive(str(tmp_path / "teams"), "zip", pkg.parent, pkg.name)
    out = tmp_path / "out"
    out.mkdir()
    root = resolve_package(Path(z), out)
    assert root == out / "_package" / pkg.name
    assert discover_teams(root) == ["AutoCog", "T1"]
    assert resolve_package(pkg, out) == pkg
    # A folder holding the package folder resolves to the package.
    assert resolve_package(out / "_package", tmp_path / "o2") == root


# ---------------------------------------------------------------------------
# 11-13. Runs from results/: theories, designs, fit budget.
# ---------------------------------------------------------------------------


def _llm_run(root: Path) -> Path:
    """A recovery run: 2 rounds (pi_1 then pi_2 killed; pi_3, pi_4 surface)
    and one proposed experiment with a repeated pair."""
    run = root / "dmb_ground_truth_single_cue_noise=0.0_llmX_run2"
    for r, (alive, killed, repl) in enumerate([(["pi_1", "pi_2"], "pi_1", "pi_3"),
                                               (["pi_3", "pi_2"], "pi_2", "pi_4")]):
        _write(run / f"rounds/round_{r:03d}/theories.json", json.dumps({
            "round_idx": r,
            "starting_theories": [{"label": a, "killed": a == killed, "theory": _TALLY} for a in alive],
            "replacement": {"label": repl, "theory": _TALLY}}))
    exp = {"validities": [0.9, 0.6], "trial_a_ratings": [[1, 0], [1, 0], [0, 0]],
           "trial_b_ratings": [[0, 1], [0, 1], [1, 1]]}
    _write(run / "observations/state.json", json.dumps(
        {"rounds": [{"observations": [{"experiment": exp, "proposer_label": "pi_1"}]}]}))
    return run


def test_load_run_theories_takes_surfaced(tmp_path):
    from scripts.compare_teams import TeamExperiment, load_run_theories

    models = load_run_theories([_llm_run(tmp_path)])
    assert [m.model_id for m in models] == ["llm/llmX/single_cue/run2/pi_3",
                                            "llm/llmX/single_cue/run2/pi_4"]
    m = models[0]
    assert (m.kind, m.team, m.family, m.generation) == ("llm", "llmX", "single_cue", 1)
    assert m.cont == {"beta": (0.1, 20.0)}
    e = TeamExperiment("x", "T", 1, np.array([0.9, 0.6]), np.array([[5.0, 4.0]]),
                       np.array([[3.0, 3.0]]), np.array([1.0]), np.array([0.0]), 10, 1)
    np.testing.assert_allclose(m.predict({"beta": 1.0}, e), [expit(-2.0)])
    assert len(load_run_theories([_llm_run(tmp_path)], which="all")) == 4


def test_load_run_designs_dedupes_pairs(tmp_path):
    from scripts.compare_teams import load_run_designs

    (e,) = load_run_designs([_llm_run(tmp_path)])
    assert e.exp_id == "llmX/single_cue/run2/r0e0"
    assert (e.team, e.family, e.round, e.rating_max, e.n_subjects) == ("llmX", "single_cue", 0, 1, 0)
    np.testing.assert_array_equal(e.A, [[1, 0], [0, 0]])
    np.testing.assert_array_equal(e.B, [[0, 1], [1, 1]])
    np.testing.assert_array_equal(e.n, [0, 0])
    np.testing.assert_allclose(e.validities, [0.9, 0.6])


def test_fit_model_single_start_and_pending_jobs(pkg):
    from scripts.compare_teams import TeamExperiment, fit_model, load_finals, pending_jobs

    m = {x.model_id: x for x in load_finals(pkg, ["T1"])}["final/T1"]
    m.mixture, m.fixed["k"] = {}, 1
    v, A = np.array([1.0, 0.0]), np.zeros((2, 2))
    B = np.array([[1.0, 0.0], [-2.0, 0.0]])
    n = np.array([1e4, 1e4])
    e = TeamExperiment("x", "T1", 1, v, A, B, n, n * expit(0.7 * (B - A) @ v), 10, 1)
    fit = fit_model(m, [e], n_random=10, n_starts=1, maxiter_per_param=40)
    assert fit["params"]["beta"] == pytest.approx(0.7, abs=1e-2)

    done = [{"model": "a", "subset": "pooled"}]
    jobs = [{"model": "a", "subset": "pooled"}, {"model": "a", "subset": "T1"},
            {"model": "b", "subset": "pooled"}]
    assert pending_jobs(jobs, done) == jobs[1:]


def test_main_end_to_end_with_a_run(pkg, tmp_path):
    import pandas as pd

    from scripts.compare_teams import main

    run = _llm_run(tmp_path / "runs")
    out = tmp_path / "out"
    assert main(["--package", str(pkg), "--out", str(out), "--workers", "1", "--n-random", "3",
                 "--run-n-random", "3", "--prior-draws", "2", "--runs", str(run)]) == 0
    runs = pd.read_csv(out / "run_theories.csv")
    assert list(runs.model) == ["llm/llmX/single_cue/run2/pi_3", "llm/llmX/single_cue/run2/pi_4"]
    designs = pd.read_csv(out / "run_designs.csv")
    assert (designs.source == "run").sum() == 1 and (designs.source == "team").sum() == 3
    for f in ("theory_map_fit_runs.png", "experiment_map_profile_runs.png", "theory_map_fit.png"):
        assert (out / f).is_file()
    fits = pd.read_csv(out / "fits.csv")
    assert set(fits[fits.model.str.startswith("llm/")].subset) == {"pooled"}
    # A second call reuses the cache: nothing left to fit.
    assert main(["--package", str(pkg), "--out", str(out), "--workers", "1", "--no-plots",
                 "--runs", str(run)]) == 0


def test_fit_model_caps_nelder_mead_evaluations(pkg):
    from scripts.compare_teams import TeamExperiment, fit_model, load_finals

    m = {x.model_id: x for x in load_finals(pkg, ["T1"])}["final/T1"]
    m.mixture, m.fixed["k"] = {}, 1
    m.cont["shift"] = (-1.0, 1.0)
    v, A = np.array([1.0, 0.0]), np.zeros((2, 2))
    B = np.array([[1.0, 0.0], [-2.0, 0.0]])
    n = np.array([100.0, 100.0])
    e = TeamExperiment("x", "T1", 1, v, A, B, n, n / 2, 10, 1)
    fit = fit_model(m, [e], n_random=10, n_starts=1, maxiter_per_param=40, max_iter=5)
    assert fit["n_evals"] <= 10 + 5 + 1
    assert fit_model(m, [e], n_random=10, n_starts=1)["n_evals"] > 16

"""Similarity of models and experiments across human teams and AutoCog, on
the cardinal-cue teams package (`teams_data_and_models.zip`).

The package holds one folder per team. Each has its experiments
(`data/round_XX/experiments/<exp>/data.csv`, or `data.txt` for AutoCog)
and its final model (`model/final_model.py`, with `NAME`, `PARAMS` and a
vectorised `predict(params, A, B, validities) -> P(B)`). AutoCog's folder
also has its theory lineage (`original/theories/round_*/theories.json`).

Steps
1. Fit every model (team finals and AutoCog's theories pi_1..pi_n) by
   maximum likelihood to all the data pooled and to each team's data.
   Finals with no free parameter are also fitted with a lapse rate.
2. Predict P(B) on every experiment at the pooled fit, and averaged over
   the declared parameter ranges (prior mean).
3. Model distances: RMS difference in P(B), teams weighted equally and
   experiments equally within a team; code distance (compression).
4. Experiment distances: discrimination profile (mean |dP(B)| for each
   pair of panel models), design features, joint predictions; per-team
   spread and novelty.
5. AutoCog's revisions: NLL of the killed, kept and new theory per round.

Usage (from the repo root):
    .venv/bin/python scripts/compare_teams.py --package path/to/teams_data_and_models.zip --out OUT
Fits are cached in OUT/fits.json; pass --refit to redo them.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
import json
import re
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compare_experiments import (_clean_source, classical_mds, code_distances,  # noqa: E402
                                         discrimination_profile, euclidean_distances,
                                         kruskal_stress, mantel, zscore)
from scripts.compare_models import binomial_nll, parameter_space, predict_p_b  # noqa: E402
from src.theory import Theory  # noqa: E402

AUTOCOG = "AutoCog"
PANEL_SEEDS = ("pi_1", "pi_2")
QUALITY_DROPS = ("high_blur", "single_key")


# ---------------------------------------------------------------------------
# 1. Loading the package.
# ---------------------------------------------------------------------------


def parse_vector(s: str) -> list:
    """'[5 4 1 1]' (numpy print) or '[5, 4]' (JSON) -> list of numbers."""
    s = s.strip()
    if "," in s:
        return json.loads(s)
    return [json.loads(x) for x in s.strip("[]").split()]


def discover_teams(root: Path) -> list[str]:
    """Team folders (those with a data/ folder), AutoCog first."""
    teams = sorted(p.name for p in Path(root).iterdir() if (p / "data").is_dir())
    return sorted(teams, key=lambda t: t != AUTOCOG)


@dataclass
class TeamExperiment:
    exp_id: str
    team: str
    round: int
    validities: np.ndarray
    A: np.ndarray          # unique pairs (n_pairs, n_experts)
    B: np.ndarray
    n: np.ndarray          # trials per pair
    kB: np.ndarray         # B choices per pair
    rating_max: int
    n_subjects: int
    family: str = ""       # results/ designs: the run's ground-truth family


def _rating_max(exp_dir: Path, A: np.ndarray, B: np.ndarray) -> int:
    for name in ("design_only.json", "design.json"):
        p = exp_dir / name
        if p.is_file():
            try:
                rm = json.loads(p.read_text()).get("rating_max")
            except (json.JSONDecodeError, AttributeError):
                rm = None
            if rm:
                return int(rm)
    return int(max(A.max(), B.max()))


def _read_trials(team: str, f: Path) -> tuple[list[tuple], set, list]:
    """(pair, chose_B) per trial, subject ids, validities."""
    trials, subjects, validities = [], set(), None
    with f.open() as fh:
        for r in csv.DictReader(fh):
            if team == AUTOCOG:
                a, b = parse_vector(r["stimulus_0"]), parse_vector(r["stimulus_1"])
                chose_b, sid = int(r["choice"]), r["participant"]
            else:
                a, b = parse_vector(r["option_a_ratings"]), parse_vector(r["option_b_ratings"])
                chose_b, sid = int(r["response"].strip().lower() == "b"), r["subject_id"]
            validities = parse_vector(r["validities"])
            subjects.add(sid)
            trials.append(((tuple(a), tuple(b)), chose_b))
    return trials, subjects, validities


def load_experiments(root: Path, teams: list[str]) -> list[TeamExperiment]:
    """Every experiment with data, repeated pairs pooled into counts."""
    out = []
    for team in teams:
        for exp_dir in sorted((Path(root) / team / "data").glob("round_*/experiments/*")):
            f = exp_dir / ("data.txt" if team == AUTOCOG else "data.csv")
            if not f.is_file():
                continue
            trials, subjects, validities = _read_trials(team, f)
            if not trials:
                continue
            counts: dict[tuple, list[int]] = {}
            for pair, chose_b in trials:
                c = counts.setdefault(pair, [0, 0])
                c[0] += 1
                c[1] += chose_b
            keys = list(counts)
            A = np.array([k[0] for k in keys], dtype=float)
            B = np.array([k[1] for k in keys], dtype=float)
            rnd = int(re.search(r"round_(\d+)", str(exp_dir)).group(1))
            out.append(TeamExperiment(
                f"{team}/r{rnd:02d}/{exp_dir.name}", team, rnd, np.array(validities, dtype=float),
                A, B, np.array([counts[k][0] for k in keys], dtype=float),
                np.array([counts[k][1] for k in keys], dtype=float),
                _rating_max(exp_dir, A, B), len(subjects)))
    return out


@dataclass
class TeamModel:
    model_id: str
    team: str
    kind: str                                   # final | autocog
    label: str
    generation: int = -1
    source: str = ""
    cont: dict = field(default_factory=dict)    # name -> (lo, hi): fitted
    fixed: dict = field(default_factory=dict)
    mixture: dict = field(default_factory=dict)  # name -> values averaged over
    fn: Callable | None = None
    theory: Theory | None = None
    lapse: bool = False                         # P(B) -> (1 - eps) P(B) + eps / 2
    family: str = ""                            # llm: the run's ground-truth family

    def _combos(self) -> list[dict]:
        combos: list[dict] = [{}]
        for name, vals in self.mixture.items():
            combos = [dict(c, **{name: v}) for c in combos for v in vals]
        return combos

    def predict(self, params: dict, e: TeamExperiment) -> np.ndarray:
        params = dict(params)
        eps = params.pop("lapse_eps", 0.0) if self.lapse else 0.0
        out = 0.0
        combos = self._combos()
        for c in combos:
            out = out + self._predict_one({**params, **c}, e)
        p = out / len(combos)
        return (1 - eps) * p + eps / 2

    def _predict_one(self, params: dict, e: TeamExperiment) -> np.ndarray:
        if self.kind == "final":
            p = {k: np.float64(v) for k, v in self.fixed.items()}
            p.update({k: np.int64(v) if isinstance(v, (int, np.integer)) else np.float64(v)
                      for k, v in params.items()})
            return np.asarray(self.fn(p, e.A, e.B, e.validities), dtype=float).reshape(-1)
        ctx = {"n_features": len(e.validities), "n_labels": 2,
               "validities": list(e.validities), "rating_max": e.rating_max}
        fixed, _ = parameter_space(self.theory, ctx)
        prm = dict(fixed)
        prm.update(params)
        return predict_p_b(self.theory, prm, [(tuple(a), tuple(b)) for a, b in zip(e.A, e.B)])


def load_finals(root: Path, teams: list[str]) -> list[TeamModel]:
    """Each team's model/final_model.py. PARAMS: a (lo, hi) tuple is fitted,
    (x, x) or a scalar is fixed, a list is a mixture averaged over."""
    out = []
    for team in teams:
        f = Path(root) / team / "model" / "final_model.py"
        if not f.is_file():
            continue
        spec = importlib.util.spec_from_file_location(f"final_{team}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        m = TeamModel(f"final/{team}", team, "final", getattr(mod, "NAME", team),
                      source=f.read_text(), fn=mod.predict)
        for k, v in mod.PARAMS.items():
            if isinstance(v, tuple) and float(v[0]) != float(v[1]):
                m.cont[k] = (float(v[0]), float(v[1]))
            elif isinstance(v, tuple):
                m.fixed[k] = float(v[0])
            elif isinstance(v, list):
                m.mixture[k] = list(v)
            else:
                m.fixed[k] = v
        out.append(m)
    return out


def lapse_variant(m: TeamModel) -> TeamModel:
    """The same model with a fitted lapse rate (for finals with nothing to fit)."""
    return TeamModel(f"{m.model_id}+lapse", m.team, m.kind, f"{m.label} + lapse",
                     source=m.source, cont={"lapse_eps": (0.0, 1.0)}, fixed=dict(m.fixed),
                     mixture=dict(m.mixture), fn=m.fn, lapse=True)


def _label_key(label: str) -> list:
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", label)]


def load_autocog(root: Path) -> tuple[list[TeamModel], list[dict]]:
    """AutoCog's theories and its round lineage (each round kills one of
    two alive theories and proposes a replacement)."""
    theories: dict[str, tuple[int, dict]] = {}
    lineage = []
    rounds = sorted((Path(root) / AUTOCOG / "original" / "theories").glob("round_*"))
    for i, rd in enumerate(rounds):
        d = json.loads((rd / "theories.json").read_text())
        alive = [s["label"] for s in d["starting_theories"]]
        for s in d["starting_theories"]:
            theories.setdefault(s["label"], (0 if i == 0 else i, s["theory"]))
        theories.setdefault(d["replacement"]["label"], (i + 1, d["replacement"]["theory"]))
        killed = next(s["label"] for s in d["starting_theories"] if s["killed"])
        lineage.append({"round": i, "alive": alive, "killed": killed,
                        "survivor": next(a for a in alive if a != killed),
                        "replacement": d["replacement"]["label"]})
    out = [_theory_model(f"autocog/{label}", AUTOCOG, "autocog", label, gen,
                         Theory.model_validate(th))
           for label, (gen, th) in sorted(theories.items(), key=lambda kv: _label_key(kv[0]))]
    return out, lineage


def _theory_model(model_id: str, team: str, kind: str, label: str, generation: int,
                  theory: Theory, family: str = "") -> TeamModel:
    """An AutoCog-style Theory: continuous ranges are fitted, discrete
    choices averaged over. Context-pinned entries (validities) are filled
    per experiment."""
    ctx = {"n_features": 4, "n_labels": 2, "validities": [0.9, 0.8, 0.7, 0.6], "rating_max": 10}
    _, free = parameter_space(theory, ctx)
    m = TeamModel(model_id, team, kind, label, generation, source=theory.predict_source,
                  theory=theory, family=family)
    for p in free:
        if p.kind == "continuous":
            m.cont[p.name] = tuple(p.bounds)
        else:
            m.mixture[p.name] = list(p.choices)
    return m


# ---------------------------------------------------------------------------
# 1b. Runs from results/ (read only): their theories and their designs.
# ---------------------------------------------------------------------------


def load_run_theories(run_dirs: list[Path], *, which: str = "surfaced") -> list[TeamModel]:
    """The theories of each run (`which` = surfaced | all), as models with
    kind "llm", team = the discovery LLM and family = the run's target."""
    from scripts.compare_models import parse_run_dir, run_theories

    out = []
    for rd in run_dirs:
        info = parse_run_dir(Path(rd))
        for label, role, gen, th in run_theories(Path(rd)):
            if which == "surfaced" and role != "surfaced":
                continue
            short = f"{info['llm']}/{info['family']}/run{info['replicate']}"
            out.append(_theory_model(f"llm/{short}/{label}", info["llm"], "llm",
                                     f"{short}/{label}", gen, th, family=info["family"]))
    return out


def load_run_designs(run_dirs: list[Path]) -> list[TeamExperiment]:
    """Each run's proposed experiments as designs with no data (n = 0):
    unique pairs in first-seen order, team = the LLM, rating_max = the
    largest rating (1 for binary cues)."""
    from scripts.compare_experiments import load_experiments as load_run_experiments

    out = []
    for e in load_run_experiments([Path(r) for r in run_dirs]):
        pairs = list(dict.fromkeys(e.pairs))
        A = np.array([a for a, _ in pairs], dtype=float)
        B = np.array([b for _, b in pairs], dtype=float)
        out.append(TeamExperiment(e.exp_id, e.llm, e.round, np.array(e.validities, dtype=float),
                                  A, B, np.zeros(len(pairs)), np.zeros(len(pairs)),
                                  max(1, int(max(A.max(), B.max()))), 0, family=e.family))
    return out


# ---------------------------------------------------------------------------
# 2. Fitting and predictions.
# ---------------------------------------------------------------------------


def total_nll(m: TeamModel, params: dict, exps: list[TeamExperiment]) -> float:
    tot = 0.0
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for e in exps:
            try:
                p = m.predict(params, e)
            except Exception:  # noqa: BLE001 - a theory may fail on some designs
                return np.inf
            if not np.all(np.isfinite(p)):
                return np.inf
            tot += binomial_nll(p, e.n, e.kB)
    return tot


def fit_model(m: TeamModel, exps: list[TeamExperiment], *, n_random: int = 100,
              seed: int = 0, n_starts: int = 2, maxiter_per_param: int = 80,
              max_iter: int | None = None) -> dict[str, Any]:
    """Maximum likelihood: `n_random` uniform draws, then bounded
    Nelder-Mead from the best `n_starts`, each run limited to
    `maxiter_per_param` x (free parameters) iterations and evaluations,
    and to `max_iter` if given."""
    from scipy.optimize import minimize

    names = list(m.cont)
    lo = np.array([m.cont[k][0] for k in names], dtype=float)
    hi = np.array([m.cont[k][1] for k in names], dtype=float)
    best: dict[str, Any] = {"nll": np.inf, "x": None, "n": 0}

    def obj(x):
        best["n"] += 1
        x = np.clip(x, lo, hi)
        v = total_nll(m, dict(zip(names, map(float, x))), exps)
        if v < best["nll"]:
            best.update(nll=v, x=x.copy())
        return v

    t0 = time.time()
    if not names:
        obj(np.array([]))
    else:
        rng = np.random.default_rng(seed)
        draws = lo + rng.random((n_random, len(names))) * (hi - lo)
        vals = np.array([obj(x) for x in draws])
        it = maxiter_per_param * len(names)
        it = it if max_iter is None else min(it, max_iter)
        for i in np.argsort(vals)[:n_starts]:
            minimize(obj, draws[i], method="Nelder-Mead", bounds=list(zip(lo, hi)),
                     options={"maxiter": it, "maxfev": it, "xatol": 1e-4, "fatol": 1e-4})
    return {"model": m.model_id, "nll": float(best["nll"]),
            "n_obs": int(sum(e.n.sum() for e in exps)), "n_free": len(names),
            "params": dict(zip(names, map(float, best["x"]))) if names else {},
            "secs": time.time() - t0, "n_evals": best["n"]}


def prior_mean(m: TeamModel, exps: list[TeamExperiment], *, n_draws: int,
               seed: int = 1) -> tuple[list[np.ndarray], int]:
    """P(B) averaged over uniform draws of the free parameters; draws that
    fail or give non-finite values are left out pair by pair. Returns the
    means and the number of pairs that lost a draw."""
    rng = np.random.default_rng(seed)
    acc = [np.zeros(len(e.n)) for e in exps]
    cnt = [np.zeros(len(e.n)) for e in exps]
    for _ in range(n_draws):
        p = {k: float(rng.uniform(*m.cont[k])) for k in m.cont}
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            for i, e in enumerate(exps):
                try:
                    q = m.predict(p, e)
                except Exception:  # noqa: BLE001
                    continue
                ok = np.isfinite(q)
                acc[i][ok] += q[ok]
                cnt[i][ok] += 1
    means = [np.where(c > 0, a / np.maximum(c, 1), np.nan) for a, c in zip(acc, cnt)]
    return means, int(sum((c < n_draws).sum() for c in cnt))


def pending_jobs(jobs: list[dict], done: list[dict]) -> list[dict]:
    """Fit jobs whose (model, subset) is not in the cache yet."""
    have = {(d["model"], d["subset"]) for d in done}
    return [j for j in jobs if (j["model"], j["subset"]) not in have]


# Worker state for process pools.
_G: dict[str, Any] = {}


def _init_worker(root: str, teams: list[str], runs: tuple[str, ...] = ()) -> None:
    root_p = Path(root)
    _G["ex"] = load_experiments(root_p, teams)
    finals = load_finals(root_p, teams)
    autocog, _ = load_autocog(root_p)
    models = finals + autocog + [lapse_variant(m) for m in finals if not m.cont]
    models += load_run_theories([Path(r) for r in runs])
    _G["models"] = {m.model_id: m for m in models}
    _G["designs"] = load_run_designs([Path(r) for r in runs])


def _fit_job(job: dict) -> dict:
    exps = [e for e in _G["ex"] if job["subset"] == "pooled" or e.team == job["subset"]]
    return {**fit_model(_G["models"][job["model"]], exps, n_random=job["n_random"],
                        n_starts=job.get("n_starts", 2),
                        maxiter_per_param=job.get("maxiter_per_param", 80),
                        max_iter=job.get("max_iter")),
            "subset": job["subset"]}


def _predict_job(job: dict) -> tuple[str, str, list, int]:
    m, ex = _G["models"][job["model"]], _G["ex"]
    if job["mode"] == "design":
        return job["model"], "design", _safe_predict(m, job["params"], _G["designs"]), 0
    if job["mode"] == "fit":
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            return job["model"], "fit", [m.predict(job["params"], e).tolist() for e in ex], 0
    means, bad = prior_mean(m, ex, n_draws=job["n_draws"])
    return job["model"], "prior", [x.tolist() for x in means], bad


def _safe_predict(m: TeamModel, params: dict, exps: list[TeamExperiment]) -> list:
    """P(B) per experiment; NaN where the model fails on a design."""
    out = []
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for e in exps:
            try:
                out.append(np.asarray(m.predict(params, e), dtype=float).tolist())
            except Exception:  # noqa: BLE001
                out.append([float("nan")] * len(e.n))
    return out


# ---------------------------------------------------------------------------
# 3. Distances and summaries.
# ---------------------------------------------------------------------------


def design_features(e: TeamExperiment) -> dict[str, float]:
    """Structural features of a cardinal design. The '_vs_' features are
    the share of pairs on which two strategies choose differently."""
    v, D = e.validities, e.B - e.A
    order = np.argsort(-v, kind="stable")
    ttb = np.zeros(len(D))
    for i, d in enumerate(D):
        for j in order:
            if d[j] != 0:
                ttb[i] = np.sign(d[j])
                break
    wadd = np.sign(D @ v)
    eq = np.sign(D.sum(1))
    tally = np.sign(np.sign(D).sum(1))
    disc = wadd != 0
    return {"n_experts": len(v), "n_pairs": len(D), "trials_per_pair": float(e.n.mean()),
            "validity_mean": float(v.mean()), "validity_sd": float(v.std()),
            "validity_range": float(v.max() - v.min()), "rating_max": e.rating_max,
            "mean_abs_diff": float(np.abs(D).mean() / e.rating_max),
            "ttb_vs_wadd": float(np.mean(ttb[disc] != wadd[disc])) if disc.any() else 0.0,
            "wadd_vs_equal": float(np.mean(eq[disc] != wadd[disc])) if disc.any() else 0.0,
            "tally_vs_equal": float(np.mean(tally != eq)),
            "equal_sum_ties": float(np.mean(eq == 0)),
            "ab_imbalance": float(abs(np.mean(wadd)))}


def experiment_weights(teams: list[str]) -> np.ndarray:
    """Teams weighted equally, experiments equally within a team."""
    teams = list(teams)
    n_teams = len(set(teams))
    return np.array([1 / (n_teams * teams.count(t)) for t in teams])


def weighted_rms(Pa: list[np.ndarray], Pb: list[np.ndarray], w: np.ndarray) -> float:
    """sqrt(sum_e w_e * mean over pairs of (Pa - Pb)^2); NaN pairs ignored,
    experiments with no finite pair skipped."""
    tot = 0.0
    for a, b, wi in zip(Pa, Pb, w):
        sq = (np.asarray(a) - np.asarray(b)) ** 2
        if np.isfinite(sq).any():
            tot += wi * float(np.nanmean(sq))
    return float(np.sqrt(tot))


def team_exploration(D: np.ndarray, teams: np.ndarray, rounds: np.ndarray,
                     team_order: list[str]) -> pd.DataFrame:
    """Per team, on an experiment distance matrix: mean pairwise distance
    within the team, mean distance of each later-round experiment to the
    nearest earlier-round one, mean distance to the nearest other team's."""
    rows = []
    for t in team_order:
        idx = np.where(teams == t)[0]
        oth = np.where(teams != t)[0]
        r = rounds[idx]
        nov = [D[i, idx[r < r[j]]].min() for j, i in enumerate(idx) if (r < r[j]).any()]
        rows.append({"team": t, "n_experiments": len(idx), "n_rounds": len(set(r)),
                     "within_team_spread": (D[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)].mean()
                                            if len(idx) > 1 else np.nan),
                     "novelty_vs_earlier_rounds": float(np.mean(nov)) if nov else np.nan,
                     "dist_to_nearest_other_team": (float(D[np.ix_(idx, oth)].min(1).mean())
                                                    if len(oth) else np.nan)})
    return pd.DataFrame(rows)


def nll_per_trial(P: list[np.ndarray], exps: list[TeamExperiment], idx: list[int]) -> float:
    return (sum(binomial_nll(P[i], exps[i].n, exps[i].kB) for i in idx)
            / sum(exps[i].n.sum() for i in idx))


def revision_rows(lineage: list[dict], P: dict[str, list[np.ndarray]],
                  exps: list[TeamExperiment], D: np.ndarray, ids: list[str]) -> pd.DataFrame:
    """Per AutoCog round: the killed -> replacement distance and the NLL per
    trial of the killed, kept and new theory, on all data and on AutoCog's."""
    every = list(range(len(exps)))
    own = [i for i, e in enumerate(exps) if e.team == AUTOCOG]
    rows = []
    for L in lineage:
        roles = {"killed": L["killed"], "survivor": L["survivor"], "new": L["replacement"]}
        mid = {r: f"autocog/{lab}" for r, lab in roles.items()}
        row = {"round": L["round"], "killed": mid["killed"], "survivor": mid["survivor"],
               "replacement": mid["new"],
               "step": float(D[ids.index(mid["killed"]), ids.index(mid["new"])])}
        for subset, idx in (("all", every), ("autocog", own)):
            for r in roles:
                row[f"nll_{subset}_{r}"] = nll_per_trial(P[mid[r]], exps, idx) if idx else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def data_summary(root: Path, exps: list[TeamExperiment], teams: list[str]) -> pd.DataFrame:
    """Per team: rounds, experiments, sessions, trials, pairs, experts, and
    recruited vs kept participants from participant_report.csv (if any)."""
    rows = []
    for t in teams:
        es = [e for e in exps if e.team == t]
        tdir = Path(root) / t
        reports = sorted(tdir.glob("data/round_*/experiments/*/participant_report.csv"))
        rec = surplus = quality = 0
        for f in reports:
            with f.open() as fh:
                for r in csv.DictReader(fh):
                    rec += 1
                    if str(r.get("kept", "")).strip().lower() != "true":
                        reason = (r.get("drop_reason") or "").strip()
                        surplus += reason == "surplus"
                        quality += reason != "surplus"
        k = [len(e.validities) for e in es]
        rows.append({"team": t,
                     "data_rounds": len(list(tdir.glob("data/round_*"))),
                     "model_rounds": len([p for p in tdir.glob("model/round_*") if p.is_dir()]),
                     "experiment_dirs": len(list(tdir.glob("data/round_*/experiments/*"))),
                     "experiments_with_data": len(es),
                     "sessions_kept": sum(e.n_subjects for e in es),
                     "trials": int(sum(e.n.sum() for e in es)),
                     "unique_pairs": int(sum(len(e.n) for e in es)),
                     "min_experts": min(k) if k else np.nan, "max_experts": max(k) if k else np.nan,
                     "median_pairs": float(np.median([len(e.n) for e in es])) if es else np.nan,
                     "recruited": rec if reports else np.nan,
                     "dropped_surplus": surplus if reports else np.nan,
                     "dropped_quality": quality if reports else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Maps.
# ---------------------------------------------------------------------------

_COLOURS = ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]


def _team_colours(teams: list[str]) -> dict[str, str]:
    return {t: _COLOURS[i % len(_COLOURS)] for i, t in enumerate(teams)}


def plot_theory_map(coords: pd.DataFrame, stats: pd.Series, lineage: list[dict],
                    teams: list[str], n_experiments: int, out_base: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = _team_colours(teams)
    ink = "#222222"
    t = coords.set_index("model")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    hub = t.loc[f"final/{AUTOCOG}"] if f"final/{AUTOCOG}" in t.index else None
    span = max(t.x.max() - t.x.min(), t.y.max() - t.y.min())
    cluster = set()
    if hub is not None:
        cluster = {m for m, r in t.iterrows()
                   if np.hypot(r.x - hub.x, r.y - hub.y) < 0.03 * span
                   and (m.startswith("autocog/") or m == f"final/{AUTOCOG}")}
    seeds = set(lineage[0]["alive"]) if lineage else set()
    for m, r in t.iterrows():
        if m.startswith("autocog/"):
            lab = m.split("/")[1]
            ax.scatter(r.x, r.y, s=55, facecolor="white" if lab in seeds else col[AUTOCOG],
                       edgecolor=col[AUTOCOG], lw=1.5, zorder=3)
            if m not in cluster:
                ax.annotate(lab, (r.x, r.y), xytext=(5, -10), textcoords="offset points",
                            fontsize=8, color=col[AUTOCOG])
        else:
            team = m.split("/")[1]
            ax.scatter(r.x, r.y, s=120, marker="s", color=col[team], edgecolor=ink, lw=0.6, zorder=4)
            if m not in cluster:
                # A label next to the AutoCog cluster goes on the side away from it.
                left = (hub is not None and r.x < hub.x
                        and np.hypot(r.x - hub.x, r.y - hub.y) < 0.1 * span)
                ax.annotate(team, (r.x, r.y), xytext=(-12, 8) if left else (7, 5),
                            textcoords="offset points", fontsize=9, color=ink,
                            ha="right" if left else "left")
    for L in lineage:
        a, b = f"autocog/{L['killed']}", f"autocog/{L['replacement']}"
        if a in t.index and b in t.index:
            ax.annotate("", (t.loc[b].x, t.loc[b].y), (t.loc[a].x, t.loc[a].y),
                        arrowprops=dict(arrowstyle="->", color=col[AUTOCOG], alpha=0.5, lw=1))
    names = sorted((m.split("/")[1] for m in cluster if m.startswith("autocog/")), key=_label_key)
    if hub is not None and names:
        ax.annotate(f"{AUTOCOG} final = " + ", ".join(names) + "\n(overlapping)", (hub.x, hub.y),
                    xytext=(40, -45), textcoords="offset points", fontsize=8.5, color=col[AUTOCOG],
                    arrowprops=dict(arrowstyle="-", color=col[AUTOCOG], lw=0.8))
    ax.set_xlabel("MDS 1")
    ax.set_ylabel("MDS 2")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"Models by predictions on all {n_experiments} team experiments, at the pooled fit\n"
                 f"(classical MDS; 2-D share {stats['variance_2d']:.0%}, stress {stats['stress']:.2f})\n"
                 "Squares: teams' final models; circles: AutoCog theories (hollow = seeds); "
                 "arrows: killed -> replacement", fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".png"), dpi=160)
    fig.savefig(out_base.with_suffix(".svg"))
    plt.close(fig)


def plot_experiment_map(coords: pd.DataFrame, stats: pd.Series, teams: list[str],
                        out_base: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = _team_colours(teams)
    counts = coords.team.value_counts()
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    # Big teams first, as small faint dots; AutoCog on top.
    order = sorted(teams, key=lambda t: (t == AUTOCOG, -counts.get(t, 0)))
    for team in order:
        g = coords[coords.team == team]
        big = counts.get(team, 0) <= 20
        ax.scatter(g.x, g.y, s=60 if big else 14, color=col[team], alpha=0.95 if big else 0.55,
                   edgecolor="white" if big else "none", lw=0.6, label=f"{team} ({len(g)})",
                   zorder=4 if big else 2)
        if team == AUTOCOG:
            for r in g.itertuples():
                ax.annotate(f"r{r.round}", (r.x, r.y), xytext=(4, 3), textcoords="offset points",
                            fontsize=7, color=col[team])
    ax.legend(frameon=False, fontsize=8.5, loc="best", title="Team (experiments)", title_fontsize=8.5)
    ax.set_xlabel("MDS 1")
    ax.set_ylabel("MDS 2")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Experiments by discrimination profile (which models they separate, at the pooled fit)\n"
                 f"(classical MDS; 2-D share {stats['variance_2d']:.0%}, stress {stats['stress']:.2f}); "
                 "AutoCog labelled by round", fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".png"), dpi=160)
    fig.savefig(out_base.with_suffix(".svg"))
    plt.close(fig)


def _runs_analysis(out, ex, designs, models, ids, run_ok, P, w, fits_df, panel, short, prof,
                   meta, mds_rows, coord_frames):
    """Run theories beside the team models, run designs beside the team
    experiments: joint distances, MDS, and per-theory / per-design tables."""
    all_ids = ids + run_ok
    D = np.array([[weighted_rms(P["fit"][a], P["fit"][b], w) for b in all_ids] for a in all_ids])
    pd.DataFrame(D, all_ids, all_ids).to_csv(out / "theory_distances_fit_runs.csv")
    Y, share = classical_mds(D)
    mds_rows.append({"space": "fit_runs", "n": len(all_ids), "variance_2d": share,
                     "stress": kruskal_stress(D, Y)})
    coord_frames.append(pd.DataFrame({"model": all_ids, "space": "fit_runs",
                                      "x": Y[:, 0], "y": Y[:, 1]}))
    pooled = fits_df[fits_df.subset == "pooled"].set_index("model")
    fin = [i for i, m in enumerate(all_ids) if models[m].kind == "final"]
    ac = all_ids.index(f"final/{AUTOCOG}") if f"final/{AUTOCOG}" in all_ids else None
    rows = []
    for i, m in enumerate(all_ids):
        if models[m].kind != "llm":
            continue
        j = fin[int(np.argmin(D[i, fin]))]
        llm, fam, run, label = m.split("/")[1:]
        rows.append({"model": m, "llm": llm, "family": fam, "run": run, "label": label,
                     "generation": models[m].generation, "n_free": int(pooled.loc[m, "n_free"]),
                     "nll_per_trial": pooled.loc[m, "nll_per_trial"],
                     "nearest_final": all_ids[j], "dist_nearest_final": D[i, j],
                     "dist_autocog_final": D[i, ac] if ac is not None else np.nan})
    run_df = pd.DataFrame(rows)
    run_df.to_csv(out / "run_theories.csv", index=False)

    dprof = pd.DataFrame([discrimination_profile({short[m]: np.asarray(P["design"][m][i])
                                                  for m in panel})
                          for i in range(len(designs))])
    ok = dprof.notna().all(axis=1).to_numpy()
    if not ok.all():
        print(f"  {int((~ok).sum())} run designs where a panel model fails; left out")
    keep = [e for e, k in zip(designs, ok) if k]
    X = np.vstack([prof.to_numpy(), dprof[ok].to_numpy()])
    De = euclidean_distances(X)
    exp_ids = [e.exp_id for e in ex] + [e.exp_id for e in keep]
    Y, share = classical_mds(De)
    mds_rows.append({"space": "exp_profile_runs", "n": len(exp_ids), "variance_2d": share,
                     "stress": kruskal_stress(De, Y)})
    coord_frames.append(pd.DataFrame({"exp_id": exp_ids, "space": "exp_profile_runs",
                                      "x": Y[:, 0], "y": Y[:, 1]}))
    n_team = len(ex)
    near = De[:, :n_team].copy()
    near[np.arange(n_team), np.arange(n_team)] = np.inf
    design_df = pd.DataFrame({
        "exp_id": exp_ids, "source": ["team"] * n_team + ["run"] * len(keep),
        "llm": list(meta.team) + [e.team for e in keep],
        "family": [""] * n_team + [e.family for e in keep],
        "round": list(meta["round"]) + [e.round for e in keep],
        "n_pairs": [len(e.n) for e in ex] + [len(e.n) for e in keep],
        "n_experts": [len(e.validities) for e in ex] + [len(e.validities) for e in keep],
        "dist_nearest_team_exp": near.min(axis=1)})
    design_df = pd.concat([design_df, pd.DataFrame(X, columns=[f"disc_{c}" for c in prof.columns])],
                          axis=1)
    design_df.to_csv(out / "run_designs.csv", index=False)
    return run_df, design_df


_FAMILY_MARKERS = {"single_cue": "o", "anti_majority": "^", "take_the_worst": "D", "ttb+wadd": "s"}
_FAMILY_NAMES = {"ttb+wadd": "human data (ttb+wadd)"}


def _llm_style(llms) -> tuple[dict, Callable[[str], str]]:
    from scripts.compare_models import llm_label, llm_styles

    return llm_styles(llms), llm_label


def _family_marker(fam: str) -> str:
    return _FAMILY_MARKERS.get(fam, "s")


def _finish(fig, ax, title: str, out_base: Path) -> None:
    import matplotlib.legend
    ax.set_xlabel("MDS 1")
    ax.set_ylabel("MDS 2")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=9.5, loc="left")
    fig.tight_layout()
    # Legends added with add_artist sit outside the axes: keep them in the file.
    extra = [a for a in ax.get_children() if isinstance(a, matplotlib.legend.Legend)]
    for suffix, kw in ((".png", {"dpi": 160}), (".svg", {})):
        fig.savefig(out_base.with_suffix(suffix), bbox_inches="tight", bbox_extra_artists=extra,
                    **kw)


def _legends(ax, styles, label, families, refs=()) -> None:
    """LLM colours, target-model shapes and, below them, the black
    reference markers (`refs`: (label, Line2D kwargs) pairs)."""
    from matplotlib.lines import Line2D

    h1 = [Line2D([], [], ls="", marker="o", color=styles[l][0], ms=7, label=label(l))
          for l in styles]
    h2 = [Line2D([], [], ls="", marker=_family_marker(f), mfc="none", mec="#444444", ms=7,
                 label=_FAMILY_NAMES.get(f, f.replace("_", " "))) for f in families]
    leg = ax.legend(handles=h1, frameon=False, fontsize=8, title="Discovery LLM",
                    title_fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.add_artist(leg)
    leg2 = ax.legend(handles=h2, frameon=False, fontsize=8, title="Run's target model",
                     title_fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 0.72))
    if refs:
        ax.add_artist(leg2)
        h3 = [Line2D([], [], ls="", label=lab, **kw) for lab, kw in refs]
        ax.legend(handles=h3, frameon=False, fontsize=8, title="Human teams",
                  title_fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 0.47))


def plot_runs_theory_map(coords: pd.DataFrame, stats: pd.Series, models: dict, n_experiments: int,
                         out_base: Path) -> None:
    """Team finals and AutoCog's theories (black / grey) with the surfaced
    theories of the results/ runs, coloured by LLM, shaped by target."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = coords.set_index("model")
    llm = t[[models[m].kind == "llm" for m in t.index]]
    styles, label = _llm_style({models[m].team for m in llm.index})
    fams = [f for f in _FAMILY_MARKERS if any(models[m].family == f for m in llm.index)]
    fig, ax = plt.subplots(figsize=(10, 7))
    for m, r in llm.iterrows():
        ax.scatter(r.x, r.y, s=38, marker=_family_marker(models[m].family),
                   color=styles[models[m].team][0], alpha=0.8, edgecolor="white", lw=0.5, zorder=3)
    for m, r in t.iterrows():
        if models[m].kind == "autocog":
            ax.scatter(r.x, r.y, s=34, marker="o", facecolor="none", edgecolor="#222222",
                       lw=1.0, zorder=4)
        elif models[m].kind == "final":
            ax.scatter(r.x, r.y, s=110, marker="s", color="#222222", edgecolor="white", lw=0.8,
                       zorder=5)
            ax.annotate(models[m].team, (r.x, r.y), xytext=(6, 5), textcoords="offset points",
                        fontsize=8.5, color="#222222", zorder=6)
    _legends(ax, styles, label, fams, refs=[
        ("Final models", dict(marker="s", color="#222222", ms=8)),
        ("AutoCog's theories", dict(marker="o", mfc="none", mec="#222222", ms=6))])
    _finish(fig, ax, f"Models by predictions on all {n_experiments} team experiments, at the pooled "
            f"fit (classical MDS; 2-D share {stats['variance_2d']:.0%}, stress {stats['stress']:.2f})\n"
            "Black squares: teams' final models; open circles: AutoCog's theories; coloured: "
            "theories the paper's runs surfaced", out_base)
    plt.close(fig)


def plot_runs_experiment_map(coords: pd.DataFrame, stats: pd.Series, design_df: pd.DataFrame,
                             out_base: Path) -> None:
    """Team experiments (grey) and the runs' proposed designs (coloured by
    LLM, shaped by target) by discrimination profile."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = coords.merge(design_df[["exp_id", "source", "llm", "family"]], on="exp_id")
    runs = c[c.source == "run"]
    styles, label = _llm_style(set(runs.llm))
    fams = [f for f in _FAMILY_MARKERS if f in set(runs.family)]
    fig, ax = plt.subplots(figsize=(10, 7))
    team = c[c.source == "team"]
    ax.scatter(team.x, team.y, s=14, marker="o", facecolor="none", edgecolor="#222222",
               alpha=0.45, lw=0.7, zorder=2)
    for (llm, fam), g in runs.groupby(["llm", "family"]):
        ax.scatter(g.x, g.y, s=22, marker=_family_marker(fam), color=styles[llm][0], alpha=0.7,
                   edgecolor="none", zorder=3)
    _legends(ax, styles, label, fams, refs=[
        ("Team experiments", dict(marker="o", mfc="none", mec="#222222", ms=5, alpha=0.6))])
    _finish(fig, ax, "Experiments by discrimination profile (which team models they separate, at "
            f"the pooled fit; classical MDS, 2-D share {stats['variance_2d']:.0%}, stress "
            f"{stats['stress']:.2f})\nOpen circles: the {len(team)} team experiments; coloured: the "
            f"{len(runs)} experiments the paper's runs proposed (binary cues, no human data)",
            out_base)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main.
# ---------------------------------------------------------------------------


def resolve_package(path: Path, out: Path) -> Path:
    """A package folder as given, or a zip extracted once under OUT."""
    path = Path(path)
    if path.is_dir():
        subs = [p for p in path.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))]
        if not discover_teams(path) and len(subs) == 1:
            return subs[0]
        return path
    dest = out / "_package"
    if not dest.is_dir():
        with zipfile.ZipFile(path) as z:
            z.extractall(dest)
    tops = [p for p in dest.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))]
    return tops[0] if len(tops) == 1 and not (dest / AUTOCOG).is_dir() else dest


def _pool_imap(fn, jobs, workers, root, teams, runs=()):
    """Results in the order they finish."""
    from concurrent.futures import as_completed

    runs = tuple(str(r) for r in runs)
    if workers <= 1:
        _init_worker(str(root), teams, runs)
        for j in jobs:
            yield fn(j)
        return
    with ProcessPoolExecutor(workers, initializer=_init_worker,
                             initargs=(str(root), teams, runs)) as pool:
        for f in as_completed([pool.submit(fn, j) for j in jobs]):
            yield f.result()


def _pool_map(fn, jobs, workers, root, teams, runs=()):
    runs = tuple(str(r) for r in runs)
    if workers <= 1:
        _init_worker(str(root), teams, runs)
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(workers, initializer=_init_worker,
                             initargs=(str(root), teams, runs)) as pool:
        return list(pool.map(fn, jobs))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", type=Path, required=True,
                    help="teams_data_and_models folder or .zip")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-random", type=int, default=100, help="random starts per fit")
    ap.add_argument("--prior-draws", type=int, default=40)
    ap.add_argument("--refit", action="store_true", help="ignore OUT/fits.json")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--runs", type=Path, nargs="*", default=[],
                    help="results/ run dirs (read only): their surfaced theories are fitted "
                         "to the team data and their experiments placed on the experiment "
                         "map; outputs *_runs.*")
    ap.add_argument("--run-n-random", type=int, default=30,
                    help="random starts per run-theory fit (then one Nelder-Mead)")
    ap.add_argument("--run-max-iter", type=int, default=300,
                    help="Nelder-Mead iterations per run-theory fit (some have 60 parameters)")
    args = ap.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    root = resolve_package(args.package, out)
    teams = discover_teams(root)
    runs = tuple(args.runs)
    _init_worker(str(root), teams, runs)
    ex, models, designs = _G["ex"], _G["models"], _G["designs"]
    _, lineage = load_autocog(root)
    ids = [m for m in models if not models[m].lapse and models[m].kind != "llm"]  # lapse: fits only
    run_ids = [m for m in models if models[m].kind == "llm"]
    print(f"{len(ex)} experiments from {len(teams)} teams; {len(ids)} models"
          + (f"; {len(run_ids)} theories and {len(designs)} designs from {len(runs)} runs"
             if runs else ""))

    summary_df = data_summary(root, ex, teams)
    summary_df.to_csv(out / "data_summary.csv", index=False)

    # 1. Fits.
    cache = out / "fits.json"
    fits = json.loads(cache.read_text()) if cache.is_file() and not args.refit else []
    jobs = [{"model": m, "subset": s, "n_random": args.n_random}
            for m in models if models[m].kind != "llm" for s in ["pooled"] + teams]
    jobs += [{"model": m, "subset": "pooled", "n_random": args.run_n_random, "n_starts": 1,
              "maxiter_per_param": 40, "max_iter": args.run_max_iter}
             for m in run_ids]                       # pooled only, smaller budget
    jobs = pending_jobs(jobs, fits)
    if jobs:
        # Slow fits first (theories, many parameters) so the pool stays busy.
        jobs.sort(key=lambda j: (models[j["model"]].kind == "final", j["subset"] != "pooled",
                                 -len(models[j["model"]].cont)))
        print(f"fitting {len(jobs)} (model, subset) pairs", flush=True)
        for i, f in enumerate(_pool_imap(_fit_job, jobs, args.workers, root, teams, runs), 1):
            fits.append(f)
            cache.write_text(json.dumps(fits))        # saved as each fit finishes
            print(f"  {i}/{len(jobs)} {f['model']} [{f['subset']}] {f['secs']:.0f}s", flush=True)
    keep = set(models)
    fits = [f for f in fits if f["model"] in keep]
    fits_df = pd.DataFrame(fits)
    fits_df["nll_per_trial"] = fits_df.nll / fits_df.n_obs
    fits_df["bic"] = fits_df.n_free * np.log(fits_df.n_obs) + 2 * fits_df.nll
    fits_df.to_csv(out / "fits.csv", index=False)
    pooled = {f["model"]: f["params"] for f in fits if f["subset"] == "pooled"}

    # 2. Predictions at the pooled fit and at the prior mean.
    run_ok = [m for m in run_ids if np.isfinite(fits_df.set_index(["model", "subset"])
                                                  .loc[(m, "pooled"), "nll"])]
    if len(run_ok) < len(run_ids):
        print(f"  {len(run_ids) - len(run_ok)} run theories fail on the team designs; left out")
    panel = [m for m in ids if models[m].kind == "final"] + \
        [f"autocog/{s}" for s in PANEL_SEEDS if f"autocog/{s}" in ids]
    pjobs = ([{"model": m, "mode": "fit", "params": pooled[m]} for m in ids + run_ok]
             + [{"model": m, "mode": "prior", "n_draws": args.prior_draws} for m in ids])
    if designs:
        pjobs += [{"model": m, "mode": "design", "params": pooled[m]} for m in panel]
    P: dict[str, dict[str, list[np.ndarray]]] = {"fit": {}, "prior": {}, "design": {}}
    for mid, mode, preds, bad in _pool_map(_predict_job, pjobs, args.workers, root, teams, runs):
        P[mode][mid] = [np.asarray(p) for p in preds]
        if bad:
            print(f"  {mid} ({mode}): {bad} pairs non-finite on some draws")

    # 3. Model distances.
    w = experiment_weights([e.team for e in ex])
    mds_rows, mantel_rows, coord_frames = [], [], []

    def add_coords(D, names, space, key="model"):
        Y, share = classical_mds(D)
        mds_rows.append({"space": space, "n": len(names), "variance_2d": share,
                         "stress": kruskal_stress(D, Y)})
        coord_frames.append(pd.DataFrame({key: names, "space": space, "x": Y[:, 0], "y": Y[:, 1]}))

    Dth = {}
    for mode in ("fit", "prior"):
        Dth[mode] = np.array([[weighted_rms(P[mode][a], P[mode][b], w) for b in ids] for a in ids])
        pd.DataFrame(Dth[mode], ids, ids).to_csv(out / f"theory_distances_{mode}.csv")
        add_coords(Dth[mode], ids, mode)
    fin_ids = [m for m in ids if models[m].kind == "final"]
    ac_ids = [m for m in ids if models[m].kind == "autocog"]
    Dcode = {}
    for name, sub in (("finals", fin_ids), ("autocog", ac_ids)):
        Dcode[name] = code_distances([_clean_source(models[m].source) for m in sub])
        pd.DataFrame(Dcode[name], sub, sub).to_csv(out / f"code_distances_{name}.csv")
    r, p = mantel(Dth["fit"], Dth["prior"], n_perm=999)
    mantel_rows.append({"a": "theory fit", "b": "theory prior", "r": r, "p": p})
    fi = [ids.index(m) for m in fin_ids]
    if len(fi) > 2:
        r, p = mantel(Dth["fit"][np.ix_(fi, fi)], Dcode["finals"], n_perm=999)
        mantel_rows.append({"a": "finals fit", "b": "finals code", "r": r, "p": p})

    # 4. Experiments.
    feats = pd.DataFrame([design_features(e) for e in ex])
    meta = pd.DataFrame([{"exp_id": e.exp_id, "team": e.team, "round": e.round,
                          "n_subjects": e.n_subjects, "n_trials": int(e.n.sum())} for e in ex])
    short = {m: m.split("/")[1] for m in panel}
    profiles = [discrimination_profile({short[m]: P["fit"][m][i] for m in panel}) for i in range(len(ex))]
    prof = pd.DataFrame(profiles)
    jprof = np.array([[np.sqrt(np.mean((P["fit"][a][i] - P["fit"][b][i]) ** 2))
                       for a, b in itertools.combinations(ids, 2)] for i in range(len(ex))])
    De = {"profile": euclidean_distances(prof.to_numpy()),
          "features": euclidean_distances(zscore(feats.to_numpy(float))),
          "joint": euclidean_distances(jprof)}
    exp_ids = [e.exp_id for e in ex]
    for s, D in De.items():
        add_coords(D, exp_ids, f"exp_{s}", key="exp_id")
    for a, b in (("profile", "features"), ("profile", "joint")):
        r, p = mantel(De[a], De[b], n_perm=499)
        mantel_rows.append({"a": f"exp {a}", "b": f"exp {b}", "r": r, "p": p})
    exp_df = pd.concat([meta, feats, prof.add_prefix("disc_")], axis=1)
    for mid in ids:
        exp_df[f"nll_{mid}"] = [binomial_nll(P["fit"][mid][i], e.n, e.kB) / e.n.sum()
                                for i, e in enumerate(ex)]
    exp_df.to_csv(out / "experiments.csv", index=False)
    explore_df = team_exploration(De["profile"], meta.team.to_numpy(), meta["round"].to_numpy(), teams)
    explore_df.to_csv(out / "team_exploration.csv", index=False)

    # 5. AutoCog's revisions.
    rev_df = revision_rows(lineage, P["fit"], ex, Dth["fit"], ids)
    rev_df.to_csv(out / "autocog_revisions.csv", index=False)

    mds_df = pd.DataFrame(mds_rows)
    mds_df.to_csv(out / "mds_summary.csv", index=False)
    pd.DataFrame(mantel_rows).to_csv(out / "mantel.csv", index=False)
    coords = pd.concat(coord_frames)
    coords.to_csv(out / "coords.csv", index=False)
    np.savez_compressed(out / "predictions_fit.npz", ids=np.array(ids), exp_ids=np.array(exp_ids),
                        **{f"e{i}": np.vstack([P["fit"][m][i] for m in ids]) for i in range(len(ex))})

    if run_ok:
        run_df, design_df = _runs_analysis(out, ex, designs, models, ids, run_ok, P, w, fits_df,
                                           panel, short, prof, meta, mds_rows, coord_frames)
        mds_df = pd.DataFrame(mds_rows)
        mds_df.to_csv(out / "mds_summary.csv", index=False)
        coords = pd.concat(coord_frames)
        coords.to_csv(out / "coords.csv", index=False)

    if not args.no_plots:
        stats = mds_df.set_index("space")
        if run_ok:
            plot_runs_theory_map(coords[coords.space == "fit_runs"], stats.loc["fit_runs"], models,
                                 len(ex), out / "theory_map_fit_runs")
            plot_runs_experiment_map(coords[coords.space == "exp_profile_runs"],
                                     stats.loc["exp_profile_runs"], design_df,
                                     out / "experiment_map_profile_runs")
        plot_theory_map(coords[coords.space == "fit"], stats.loc["fit"], lineage, teams, len(ex),
                        out / "theory_map_fit")
        ec = coords[coords.space == "exp_profile"].merge(meta[["exp_id", "team", "round"]], on="exp_id")
        plot_experiment_map(ec, stats.loc["exp_profile"], teams, out / "experiment_map_profile")

    pd.set_option("display.width", 220)
    print("\nData:")
    print(summary_df.to_string(index=False))
    print("\nFits (NLL per trial; chance = 0.693):")
    piv = fits_df[~fits_df.model.isin(run_ids)].pivot(
        index="model", columns="subset", values="nll_per_trial")[["pooled"] + teams]
    print(piv.round(3).to_string())
    print("\nMDS:")
    print(mds_df.round(3).to_string(index=False))
    print("\nMantel:")
    print(pd.DataFrame(mantel_rows).round(3).to_string(index=False))
    print("\nTeam exploration:")
    print(explore_df.round(3).to_string(index=False))
    print("\nAutoCog revisions:")
    print(rev_df.round(3).to_string(index=False))
    if run_ok:
        print("\nRun theories (surfaced), median per LLM x target family:")
        print(run_df.groupby(["family", "llm"])[["nll_per_trial", "dist_nearest_final",
                                                 "dist_autocog_final"]]
              .median().round(3).to_string())
        print("\nRun designs, median per LLM x target family:")
        print(design_df[design_df.source == "run"].groupby(["family", "llm"])
              [["n_pairs", "n_experts", "dist_nearest_team_exp"]].median().round(3).to_string())
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

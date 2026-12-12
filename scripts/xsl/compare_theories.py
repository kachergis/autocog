"""Theory-comparison metrics of `scripts/compare_models.py`, `compare_experiments.py`
and `explore_revise.py`, applied to the XSL theories.

The originals work on binary-choice heuristics fitted to Hilbig & Moshagen
pairs. Here the theories are XSL learners (`learn` source + parameter bounds)
with random-ability fits on the 47-condition corpus, and the "experiments"
are the 47 corpus conditions plus the 9 Phase 3 designs in
`results/xsl/designs_*/queue.json`.

1. **Complexity** (per theory): declared free parameters (and how many never
   appear as a string key in `learn`), fitted ones at a bound, code length of
   `learn` (lines / tokens / AST nodes / branches / gzip bytes, comments and
   docstrings stripped) and of the prose description; NLL / AIC / BIC of the
   full fit; stored held-out NLL (warm, random folds) and, where it exists,
   cold-grouped held-out NLL (`results/xsl/cv_checks*`, `tilles_corrected`,
   `subject_xsl_01_02`). `xsl_01`/`02` come from their random-ability refits.
2. **Predictions.** Each theory's population-mean accuracy on every corpus
   test item (31266 choices over 47 conditions) at its full-corpus fit, and
   the prior-predictive mean and SD over `--n-prior` uniform draws from its
   declared bounds (lapse .001, `ability_sd` 1.5 for every theory, so the
   flexibility is the learner's). `prior_pred_sd` is the mean over items of
   the SD across draws. `human_rms` is the RMS distance from human mean
   accuracy, conditions weighted equally (as all distances below).
3. **Theory spaces.** Pairwise distances between theories:
     corpus   RMS difference in fitted predictions, conditions weighted equally
     prior    the same with prior-predictive means
     designs  RMS difference on the 9 designs (designs weighted equally),
              predictions recomputed from the current fits
     code     symmetrised normalized compression distance between `learn`
              sources
   plus Pearson r / SSE / MAE over the pooled corpus items (fit and prior).
   Each space is embedded with classical MDS; Mantel tests compare them.
4. **Experiment space.** Each corpus condition and design gets a
   disagreement profile over all theory pairs (mean |acc_a - acc_b| over its
   items); distances between profiles are embedded with MDS. `disagree_*`
   is the mean of the profile over all / generated / incumbent pairs: how
   much an experiment separates those theories.
5. **Revisions.** Each generated theory's parent is the best leaderboard
   theory shown to the generator when it was written (`BEST LEADERBOARD
   THEORY` in each round's first prompt) or the debate's revision target.
   Per edge: step size in behaviour (corpus, designs) and code, progress
   toward people (T = human_rms; progress = T(parent) - T(child)),
   efficiency = progress / step_corpus (1 = straight toward the data),
   held-out NLL change, and parameter / code growth.

Outputs under `--out` (default results/xsl/compare_theories): theories.csv,
pairwise.csv, distances_<space>.csv, theory_coords.csv, experiments.csv,
experiment_coords.csv, mds_summary.csv, mantel.csv, revisions.csv,
predictions.npz, and figures.

    .venv/bin/python scripts/xsl/compare_theories.py --workers 12
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_experiments import (  # noqa: E402
    _clean_source,
    classical_mds,
    code_distances,
    kruskal_stress,
    mantel,
)
from scripts.compare_models import (  # noqa: E402
    _param_used,
    code_metrics,
    description_metrics,
    pairwise_prediction_similarity,
)
from src.xsl.corpus import load_corpus  # noqa: E402
from src.xsl.design import arm_from_spec  # noqa: E402
from src.xsl.fitting import experiment_family, population_accuracy  # noqa: E402
from src.xsl.theory import XSLTheory  # noqa: E402

RESULTS = ROOT / "results" / "xsl"
LEADERBOARD = RESULTS / "debate_xsl_12_vs_inc_fazly_gated" / "leaderboard.json"
REPLACE = [RESULTS / "tilles_corrected" / "leaderboard.json"]
# theories missing from the debate leaderboard, refitted under the random-ability objective
ADD = [RESULTS / "subject_xsl_01_02" / "leaderboard.json"]
COLD_CV = [RESULTS / "cv_checks" / "cv.json", RESULTS / "cv_checks_robust" / "cv.json",
           RESULTS / "tilles_corrected" / "cv.json", RESULTS / "subject_xsl_01_02" / "cv.json"]
PRIOR_LAPSE, PRIOR_ABILITY_SD = 0.001, 1.5

# Parent of each generated theory: the round's starting best (generation) or
# the debate's revision target. From results/xsl/mode_b*/round_*/prompts and
# results/xsl/debate_xsl_12_vs_inc_fazly_gated/debate.json.
PARENTS = {
    "xsl_01": "kachergis", "xsl_02": "xsl_01", "xsl_03": "xsl_02", "xsl_04": "xsl_03",
    "xsl_05": "xsl_04", "xsl_06": "xsl_05", "xsl_07": "xsl_04", "xsl_08": "xsl_07",
    "xsl_09": "xsl_08", "xsl_10": "xsl_09", "xsl_11": "xsl_10", "xsl_12": "xsl_10",
    "xsl_13": "xsl_12", "xsl_14": "xsl_13",
}
REVISION_SOURCE = {"xsl_13": "debate", "xsl_14": "debate"}


def group_of(label: str) -> str:
    if label.startswith("xsl_"):
        return "generated"
    return "baseline" if label == "baseline" else "incumbent"


# --- loading ---------------------------------------------------------------------------

def load_entries(leaderboard: Path, replace: list[Path],
                 add: list[Path] = ()) -> list[dict[str, Any]]:
    """Leaderboard entries; `replace` files override same-label entries, `add` files
    contribute labels the leaderboard lacks."""
    entries = {e["label"]: e for e in json.loads(leaderboard.read_text())}
    for path, adding in [(p, False) for p in replace] + [(p, True) for p in add]:
        if path.exists():
            for e in json.loads(path.read_text()):
                if (e["label"] in entries) != adding:
                    src = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
                    entries[e["label"]] = {**e, "replaced_from": str(src)}
    return list(entries.values())


def cold_grouped(paths: list[Path]) -> dict[str, float]:
    out: dict[str, float] = {}
    for path in paths:
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        if isinstance(d, list):  # robust_refit cv.json: entries scored with one scheme
            for e in d:
                if e.get("scheme") == "cold-grouped":
                    out[e["label"]] = e["heldout_nll"]
        else:  # cv_checks: label -> {warm, random, grouped}
            for label, v in d.items():
                if "grouped" in v:
                    out[label] = v["grouped"]["heldout_nll"]  # later files (larger budget) win
    return out


def load_designs() -> list[dict[str, Any]]:
    designs = []
    for path in sorted(RESULTS.glob("designs_*/queue.json")):
        for q in json.loads(path.read_text()):
            d = q["design"]
            arms = [arm_from_spec(d["name"], a["name"], a) for a in d["arms"]]
            designs.append({"id": d["name"], "pair": "/".join(q["pair"]), "arms": arms,
                            "frozen": q["predictions"]})
    return designs


# --- workers ---------------------------------------------------------------------------

_CORPUS = None


def _corpus():
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = load_corpus(subjects=False)
    return _CORPUS


def _accuracies(learner, params, conditions) -> list[np.ndarray]:
    return [np.asarray(population_accuracy(learner, params, c), dtype=float) for c in conditions]


def _theory_job(job: dict[str, Any]) -> dict[str, Any]:
    theory = XSLTheory(**job["theory"])
    learner = theory.learner()
    corpus = _corpus()
    fit = _accuracies(learner, job["params"], corpus)
    designs = []
    for d in job["designs"]:
        arms = [arm_from_spec(d["id"], a["name"], a) for a in d["arms"]]
        try:
            designs.append(np.concatenate(_accuracies(learner, job["params"], [a.condition for a in arms])))
        except Exception:  # noqa: BLE001 - a learner may fail on a design shape
            designs.append(np.full(sum(a.condition.n_items for a in arms), np.nan))
    rng = np.random.default_rng([job["seed"], job["index"]])
    free = theory.free_parameters
    draws, failed = [], 0
    for _ in range(job["n_prior"]):
        params = theory.full_params({k: float(rng.uniform(lo, hi)) for k, (lo, hi) in free.items()})
        params.update(lapse=PRIOR_LAPSE, ability_sd=PRIOR_ABILITY_SD)
        try:
            acc = np.concatenate(_accuracies(learner, params, corpus))
        except Exception:  # noqa: BLE001
            failed += 1
            continue
        if np.all(np.isfinite(acc)):
            draws.append(acc)
        else:
            failed += 1
    draws = np.array(draws)
    return {"label": job["label"], "fit": fit, "designs": designs,
            "prior_mean": draws.mean(axis=0), "prior_sd": draws.std(axis=0), "prior_failed": failed,
            "n_prior_ok": len(draws)}


# --- distances -------------------------------------------------------------------------

def split(v: np.ndarray, sizes: list[int]) -> list[np.ndarray]:
    return np.split(v, np.cumsum(sizes)[:-1])


def rms_by_block(blocks_a: list[np.ndarray], blocks_b: list[np.ndarray]) -> float:
    """RMS difference with each block (condition / design) weighted equally."""
    return float(np.sqrt(np.mean([np.mean((a - b) ** 2) for a, b in zip(blocks_a, blocks_b)])))


def distance_matrix(blocks: list[list[np.ndarray]]) -> np.ndarray:
    n = len(blocks)
    D = np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        D[i, j] = D[j, i] = rms_by_block(blocks[i], blocks[j])
    return D


def experiment_profiles(per_theory: list[list[np.ndarray]]) -> np.ndarray:
    """(experiments x theory pairs): mean |acc_a - acc_b| over each experiment's items."""
    T, E = len(per_theory), len(per_theory[0])
    iu = np.triu_indices(T, 1)
    prof = np.empty((E, len(iu[0])))
    for e in range(E):
        M = np.stack([per_theory[t][e] for t in range(T)])
        prof[e] = np.abs(M[:, None, :] - M[None, :, :]).mean(axis=2)[iu]
    return prof


# --- figures ---------------------------------------------------------------------------

GROUP_COLOURS = {"generated": "#1f77b4", "incumbent": "#d62728", "baseline": "#7f7f7f"}


def plot_theory_map(coords: pd.DataFrame, space: str, out: Path, *, var: float, stress: float,
                    lineage: bool) -> None:
    import matplotlib.pyplot as plt

    from scripts.figure_style import save_figure, style_axes

    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(14, 6.5))
    xy = coords.set_index("label")[["x", "y"]]
    gen = coords[coords.group == "generated"]
    for a, rows in ((ax, coords), (zoom, gen)):
        if lineage:
            for child, parent in PARENTS.items():
                if child in rows.label.values and parent in rows.label.values:
                    a.annotate("", xy=xy.loc[child], xytext=xy.loc[parent],
                               arrowprops={"arrowstyle": "->", "color": "#bbbbbb", "lw": 1})
        for _, r in rows.iterrows():
            a.scatter(r.x, r.y, s=40, color=GROUP_COLOURS[r.group], zorder=3)
            a.annotate(r.label.replace("inc_", ""), (r.x, r.y), fontsize=9, xytext=(4, 3),
                       textcoords="offset points")
        style_axes(a, xlabel="MDS 1", ylabel="MDS 2" if a is ax else None)
    ax.set_title(f"theories, {space} space (2-D share {var:.2f}, stress {stress:.2f})", fontsize=11)
    zoom.set_title("generated theories only (same coordinates)", fontsize=11)
    save_figure(fig, out / f"theory_map_{space}")
    plt.close(fig)


def plot_experiment_map(exps: pd.DataFrame, coords: np.ndarray, out: Path, *, var: float,
                        stress: float) -> None:
    import matplotlib.pyplot as plt

    from scripts.figure_style import save_figure, style_axes

    fig, ax = plt.subplots(figsize=(8, 6.5))
    fams = sorted(set(exps.family) - {"design"})
    cmap = plt.get_cmap("tab10")
    colour = {f: cmap(i % 10) for i, f in enumerate(["singleton"] + [f for f in fams if f != "singleton"])}
    for (_, r), (x, y) in zip(exps.iterrows(), coords):
        design = r.kind == "design"
        ax.scatter(x, y, s=30 + 400 * r.disagree_all, marker="*" if design else "o",
                   color="black" if design else colour[r.family], alpha=0.8, zorder=3)
        if design or r.disagree_all > exps.disagree_all.quantile(0.9):
            ax.annotate(r.id if design else r.id, (x, y), fontsize=7, xytext=(4, 3), textcoords="offset points")
    handles = [plt.Line2D([], [], marker="o", ls="", color=colour[f], label=f) for f in colour]
    handles.append(plt.Line2D([], [], marker="*", ls="", color="black", label="Phase 3 design", markersize=10))
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="best")
    style_axes(ax, xlabel="MDS 1", ylabel="MDS 2")
    ax.set_title(f"experiments by theory disagreement (2-D share {var:.2f}, stress {stress:.2f});"
                 " size = mean disagreement", fontsize=10)
    save_figure(fig, out / "experiment_map")
    plt.close(fig)


def plot_complexity(theories: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    from scripts.figure_style import save_figure, style_axes

    t = theories[theories.label != "baseline"]
    cols = [("n_free_declared", "declared free parameters"), ("code_tokens", "code tokens"),
            ("prior_pred_sd", "prior-predictive SD")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, (c, name) in zip(axes, cols):
        for _, r in t.iterrows():
            ax.scatter(r[c], r.heldout_nll, color=GROUP_COLOURS[r.group], s=35)
            ax.annotate(r.label.replace("inc_", ""), (r[c], r.heldout_nll), fontsize=8,
                        xytext=(3, 2), textcoords="offset points")
        style_axes(ax, xlabel=name, ylabel="held-out NLL (stored, warm random)" if c == cols[0][0] else None)
    save_figure(fig, out / "complexity_vs_heldout")
    plt.close(fig)


# --- main ------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaderboard", type=Path, default=LEADERBOARD)
    ap.add_argument("--replace", type=Path, nargs="*", default=REPLACE,
                    help="leaderboards whose entries replace same-label ones (default: corrected tilles)")
    ap.add_argument("--add", type=Path, nargs="*", default=ADD,
                    help="leaderboards whose new labels are added (default: xsl_01/02 refits)")
    ap.add_argument("--n-prior", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=RESULTS / "compare_theories")
    args = ap.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    entries = load_entries(args.leaderboard, args.replace, args.add)
    labels = [e["label"] for e in entries]
    corpus = load_corpus(subjects=False)
    sizes = [c.n_items for c in corpus]
    human = np.concatenate([c.accuracy for c in corpus])
    designs = load_designs()
    design_json = [{"id": d["id"], "arms": [a.to_json() for a in d["arms"]]} for d in designs]

    jobs = [{"label": e["label"], "theory": e["theory"], "params": e["fit"]["params"],
             "designs": design_json, "n_prior": args.n_prior, "seed": args.seed, "index": i}
            for i, e in enumerate(entries)]
    print(f"{len(jobs)} theories x ({len(corpus)} conditions + {len(designs)} designs, "
          f"{args.n_prior} prior draws)", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results = {r["label"]: r for r in pool.map(_theory_job, jobs)}
    res = [results[lab] for lab in labels]

    # sanity: recomputed design predictions vs the frozen ones (identical fits except tilles)
    max_dev = {}
    for d_i, d in enumerate(designs):
        for r in res:
            frozen = d["frozen"].get(r["label"], {}).get("items")
            if frozen:
                f = np.concatenate([frozen[a.name] for a in d["arms"]])
                max_dev[(d["id"], r["label"])] = float(np.nanmax(np.abs(f - r["designs"][d_i])))
    dev = pd.Series(max_dev)
    print("max |recomputed - frozen| design prediction:",
          dev.drop(index=[k for k in dev.index if k[1] == "inc_tilles"]).max().round(6),
          "(tilles, refit:", dev[[k for k in dev.index if k[1] == "inc_tilles"]].max().round(3), ")")

    fit_blocks = [r["fit"] for r in res]
    prior_blocks = [split(r["prior_mean"], sizes) for r in res]
    design_blocks = [r["designs"] for r in res]
    human_blocks = split(human, sizes)
    np.savez_compressed(out / "predictions.npz", labels=np.array(labels),
                        conditions=np.array([c.label for c in corpus]),
                        designs=np.array([d["id"] for d in designs]),
                        fit=np.stack([np.concatenate(b) for b in fit_blocks]),
                        prior_mean=np.stack([r["prior_mean"] for r in res]),
                        prior_sd=np.stack([r["prior_sd"] for r in res]),
                        design=np.stack([np.concatenate(b) for b in design_blocks]), human=human)

    # 1. per-theory table
    cold = cold_grouped(COLD_CV)
    rows = []
    for e, r in zip(entries, res):
        th = XSLTheory(**e["theory"])
        free = th.free_parameters
        fit = e["fit"]
        rows.append({
            "label": e["label"], "group": group_of(e["label"]), "name": th.name,
            "n_free_declared": len(free), "n_fixed": len(th.fixed_parameters),
            # ch_dec is read by the scorer (choice decisiveness), not by learn
            "n_free_unused": sum(p != "ch_dec" and not _param_used(p, th.learn_source) for p in free),
            "n_free_fit": fit["n_free"],
            "at_bound": ",".join(p for p in fit.get("at_bound", []) if p != "lapse"),
            **code_metrics(th.learn_source), **description_metrics(th.description),
            "nll": fit["nll"], "aic": fit["aic"], "bic": fit["bic"], "wsse": fit["weighted_sse"],
            # replaced/added entries (corrected tilles, xsl_01/02) were scored cold-grouped only
            "heldout_nll": (np.nan if e["cv"].get("scheme", "unrecorded") == "cold-grouped"
                            else e["cv"]["heldout_nll"]),
            "heldout_nll_cold_grouped": cold.get(e["label"], np.nan),
            "human_rms": rms_by_block(r["fit"], human_blocks),
            "prior_human_rms": rms_by_block(prior_blocks[labels.index(e["label"])], human_blocks),
            "prior_pred_sd": float(r["prior_sd"].mean()), "prior_draws_failed": r["prior_failed"],
            "design_failures": int(sum(np.isnan(b).any() for b in r["designs"])),
            "replaced_from": e.get("replaced_from", ""),
        })
    theories = pd.DataFrame(rows).drop(columns=["uses_history"])
    theories = theories.sort_values(["heldout_nll", "heldout_nll_cold_grouped"]).reset_index(drop=True)
    theories.to_csv(out / "theories.csv", index=False)

    # 2-3. theory spaces
    D = {
        "corpus": distance_matrix(fit_blocks),
        "prior": distance_matrix(prior_blocks),
        "designs": distance_matrix(design_blocks),
        "code": code_distances([_clean_source(e["theory"]["learn_source"]) for e in entries]),
    }
    for space, M in D.items():
        pd.DataFrame(M, index=labels, columns=labels).to_csv(out / f"distances_{space}.csv")

    pw = []
    fit_flat = [np.concatenate(b) for b in fit_blocks]
    for i, j in itertools.combinations(range(len(labels)), 2):
        f = pairwise_prediction_similarity(fit_flat[i], fit_flat[j])
        p = pairwise_prediction_similarity(res[i]["prior_mean"], res[j]["prior_mean"])
        pw.append({"a": labels[i], "b": labels[j], "groups": "/".join(sorted({group_of(labels[i]), group_of(labels[j])})),
                   **{f"fit_{k}": v for k, v in f.items()}, **{f"prior_{k}": v for k, v in p.items()},
                   **{f"dist_{s}": M[i, j] for s, M in D.items()}})
    pairwise = pd.DataFrame(pw)
    pairwise.to_csv(out / "pairwise.csv", index=False)

    coords, mds = [], []
    for space, M in D.items():
        Y, var = classical_mds(M)
        stress = kruskal_stress(M, Y)
        mds.append({"map": f"theories_{space}", "n": len(M), "var_2d": var, "stress": stress})
        c = pd.DataFrame({"label": labels, "group": [group_of(x) for x in labels], "space": space,
                          "x": Y[:, 0], "y": Y[:, 1]})
        coords.append(c)
        plot_theory_map(c, space, out, var=var, stress=stress, lineage=space in ("corpus", "code"))
    pd.concat(coords).to_csv(out / "theory_coords.csv", index=False)

    mant = []
    for (s1, M1), (s2, M2) in itertools.combinations(D.items(), 2):
        r, p = mantel(M1, M2, seed=args.seed)
        mant.append({"space_a": s1, "space_b": s2, "theories": "all", "spearman_r": r, "p": p})
        gen = [i for i, x in enumerate(labels) if x.startswith("xsl_")]
        r, p = mantel(M1[np.ix_(gen, gen)], M2[np.ix_(gen, gen)], seed=args.seed)
        mant.append({"space_a": s1, "space_b": s2, "theories": "generated", "spearman_r": r, "p": p})
    pd.DataFrame(mant).to_csv(out / "mantel.csv", index=False)

    # 4. experiment space: corpus conditions + designs
    per_theory = [fit_blocks[t] + design_blocks[t] for t in range(len(labels))]
    ok = [t for t in range(len(labels)) if not any(np.isnan(b).any() for b in per_theory[t])]
    prof = experiment_profiles([per_theory[t] for t in ok])
    ok_labels = [labels[t] for t in ok]
    pairs = list(itertools.combinations(range(len(ok)), 2))
    sel = {g: [k for k, (i, j) in enumerate(pairs) if group_of(ok_labels[i]) == g == group_of(ok_labels[j])]
           for g in ("generated", "incumbent")}
    mixed = [k for k, (i, j) in enumerate(pairs)
             if {group_of(ok_labels[i]), group_of(ok_labels[j])} == {"generated", "incumbent"}]
    exps = pd.DataFrame({
        "id": [c.label for c in corpus] + [d["id"] for d in designs],
        "kind": ["corpus"] * len(corpus) + ["design"] * len(designs),
        "family": [experiment_family(c.label) if experiment_family(c.label) != c.label else "singleton"
                   for c in corpus] + ["design"] * len(designs),
        "pair": [""] * len(corpus) + [d["pair"] for d in designs],
        "n_items": sizes + [sum(a.condition.n_items for a in d["arms"]) for d in designs],
        "disagree_all": prof.mean(axis=1),
        "disagree_generated": prof[:, sel["generated"]].mean(axis=1),
        "disagree_incumbent": prof[:, sel["incumbent"]].mean(axis=1),
        "disagree_gen_vs_inc": prof[:, mixed].mean(axis=1),
    })
    exps["human_acc"] = [float(c.accuracy.mean()) for c in corpus] + [np.nan] * len(designs)
    exps.to_csv(out / "experiments.csv", index=False)
    from scripts.compare_experiments import euclidean_distances
    DE = euclidean_distances(prof)
    Y, var = classical_mds(DE)
    stress = kruskal_stress(DE, Y)
    mds.append({"map": "experiments", "n": len(DE), "var_2d": var, "stress": stress})
    pd.DataFrame({"id": exps.id, "x": Y[:, 0], "y": Y[:, 1]}).to_csv(out / "experiment_coords.csv", index=False)
    plot_experiment_map(exps, Y, out, var=var, stress=stress)
    pd.DataFrame(mds).to_csv(out / "mds_summary.csv", index=False)

    # 5. revisions
    idx = {x: i for i, x in enumerate(labels)}
    t = theories.set_index("label")
    revs = []
    for child, parent in PARENTS.items():
        if child not in idx or parent not in idx:
            continue
        i, j = idx[parent], idx[child]
        step = D["corpus"][i, j]
        progress = t.human_rms[parent] - t.human_rms[child]
        best_before = t.human_rms[[x for x in labels if x.startswith("xsl_") and x < child] + ["kachergis"]].min()
        revs.append({
            "parent": parent, "child": child, "source": REVISION_SOURCE.get(child, "generation"),
            "step_corpus": step, "step_designs": D["designs"][i, j], "step_code": D["code"][i, j],
            "progress_human_rms": progress, "efficiency": progress / step if step > 1e-3 else np.nan,
            "new_beats_best": bool(t.human_rms[child] < best_before),
            "d_heldout_nll": t.heldout_nll[child] - t.heldout_nll[parent],
            "d_heldout_nll_cold_grouped": t.heldout_nll_cold_grouped[child] - t.heldout_nll_cold_grouped[parent],
            "d_n_free": t.n_free_declared[child] - t.n_free_declared[parent],
            "d_code_tokens": t.code_tokens[child] - t.code_tokens[parent],
        })
    pd.DataFrame(revs).to_csv(out / "revisions.csv", index=False)
    plot_complexity(theories, out)

    pd.set_option("display.width", 200)
    print(theories[["label", "n_free_declared", "n_free_unused", "code_tokens", "heldout_nll",
                    "heldout_nll_cold_grouped", "human_rms", "prior_pred_sd"]].round(4).to_string())
    print(pd.DataFrame(mant).round(3).to_string())
    print(pd.DataFrame(revs).round(4).to_string())
    print(pd.DataFrame(mds).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

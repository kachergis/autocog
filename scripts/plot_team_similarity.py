"""Paper figure: how similar AutoCog's models and experiments are to those
of the five research teams.

    .venv/bin/python scripts/plot_team_similarity.py --analysis ANALYSIS \\
        --package PKG --out OUT

PKG is the package from correct_teams_package.py and ANALYSIS an output
folder of compare_teams.py run on it. Nothing is refitted here.

A  Models placed by the RMS difference between their predicted choice
   proportions on every experiment, at the pooled maximum-likelihood fit.
B  Experiments placed by which final models they separate: the mean
   |dP(B)| for each pair of the final models (one per team, so no team's
   intermediate models shape the space).
C  Spread of each team's experiments in the space of B, and mean distance
   to the nearest experiment of another research team. Small designs
   scatter more, so every research-team experiment is thinned at random to
   the size of an AutoCog experiment (mean and central 95% of N_REP
   draws); pale marks show the full designs.

Writes FigureModelSimilarity.{pdf,png,svg} (178 mm wide, palette of
figure_style.py and Figure 6) and team_similarity_exploration.csv. Teams
are numbered as in Figure 6, by the SHA-256 hash of their model files, and
never named.

Two SI figures are optional:
--design DIR                 FigureSNeutral: the space of design_space.py,
    which compares experiments by the trials they show and uses no model.
--runs-analysis DIR          FigureSLLMs: models and experiments from the
    recovery runs of five LLMs (compare_teams.py --runs), in the spaces
    of A and B.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compare_experiments import (classical_mds, euclidean_distances,  # noqa: E402
                                         kruskal_stress)
from scripts.figure_style import GRAY, NEUTRAL_HARMONY  # noqa: E402

AUTOCOG = "AutoCog"
MM = 1 / 25.4
INK, GREY = "#142332", "#364758"                     # Figure 6
SAND, OCHRE = NEUTRAL_HARMONY["sandy"], "#805611"
TEAM = "#973F73"
SLOTS = {                                            # AutoCog's models, colours of Figure 5
    "pi_1": ("TTB", NEUTRAL_HARMONY["sage"], "#46715C"),
    "pi_2": ("Tallying", NEUTRAL_HARMONY["slate"], NEUTRAL_HARMONY["slate"]),
    "pi_6": ("Satisficing\nWADD", NEUTRAL_HARMONY["terracotta"], "#A84C33"),
    "pi_7": ("Diminishing\nReturns WADD", SAND, OCHRE),
}
LABEL_AT = {              # A: label offset in points, alignment, leader line
    "Team 1": (17, -12, "left", True), "Team 2": (-4, 9, "center", False),
    "Team 3": (6, 0, "left", False), "Team 4": (-7, -17, "center", True),
    "Team 5": (-3, -9, "center", False), "pi_1": (-5, -10, "center", False),
    "pi_2": (6, 2, "left", False), "pi_6": (-7, 0, "right", False),
    "pi_7": (24, 1, "left", True)}


# ---------------------------------------------------------------------------
# Analysis.
# ---------------------------------------------------------------------------


def team_labels(teams, package: Path) -> dict[str, str]:
    """AutoCog, then Team 1.. in the order of the SHA-256 hash of each
    team's model/final_model.py, as in Figure 6."""
    rest = sorted(set(teams) - {AUTOCOG}, key=lambda t: hashlib.sha256(
        (Path(package) / t / "model" / "final_model.py").read_bytes()).hexdigest())
    return {AUTOCOG: AUTOCOG, **{t: f"Team {i}" for i, t in enumerate(rest, 1)}}


def pair_differences(P: np.ndarray, panel: list[int]) -> np.ndarray:
    """|P_a - P_b| per option pair (rows) and pair of panel models (columns)."""
    return np.stack([np.abs(P[a] - P[b]) for a, b in itertools.combinations(panel, 2)], axis=1)


def spread_and_nearest(X: np.ndarray, teams: np.ndarray, reference: str = AUTOCOG) -> dict:
    """Per team: mean distance between its experiments, and mean distance
    from each to the nearest experiment of another team. `reference` is never
    a neighbour, so every team is held against research teams only."""
    D, out = euclidean_distances(X), {}
    for t in dict.fromkeys(teams):
        i = np.where(teams == t)[0]
        j = np.where((teams != t) & (teams != reference))[0]
        out[t] = (D[np.ix_(i, i)][np.triu_indices(len(i), 1)].mean() if len(i) > 1 else np.nan,
                  D[np.ix_(i, j)].min(1).mean() if len(j) else np.nan)
    return out


def size_control(features: list[np.ndarray], teams: np.ndarray, *, reference: str = AUTOCOG,
                 n_rep: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Spread and nearest distance with every other experiment thinned to a
    size drawn from the reference team's. `features[i]` holds one row per
    option pair; an experiment is the mean of its rows."""
    rng = np.random.default_rng(seed)
    sizes = np.array([len(f) for f, t in zip(features, teams) if t == reference])
    full = spread_and_nearest(np.stack([f.mean(0) for f in features]), teams, reference)
    reps: dict[str, list] = {t: [] for t in full}
    for _ in range(n_rep):
        X = np.stack([
            f.mean(0) if t == reference
            else f[rng.choice(len(f), min(len(f), rng.choice(sizes)), replace=False)].mean(0)
            for f, t in zip(features, teams)])
        for t, v in spread_and_nearest(X, teams, reference).items():
            reps[t].append(v)
    rows = []
    for t, v in reps.items():
        v = np.array(v)
        lo, hi = np.percentile(v, [2.5, 97.5], axis=0)
        rows.append({"team": t, "n_experiments": int((teams == t).sum())} | {
            f"{c}{s}": x[k] for k, c in enumerate(("spread", "nearest"))
            for s, x in (("", v.mean(0)), ("_lo", lo), ("_hi", hi), ("_full", full[t]))})
    return pd.DataFrame(rows)


def load_analysis(folder: Path) -> dict:
    z = np.load(folder / "predictions_fit.npz")
    ids = [str(i) for i in z["ids"]]
    exp_ids = [str(e) for e in z["exp_ids"]]
    panel = [i for i, m in enumerate(ids) if m.startswith("final/") and "+lapse" not in m]
    D = pd.read_csv(folder / "theory_distances_fit.csv", index_col=0)
    # AutoCog's final is the last model of its lineage: draw it once.
    keep = [m for m in D.index if m != f"final/{AUTOCOG}" and "+lapse" not in m]
    return {"exp_ids": exp_ids,
            "teams": np.array([e.split("/")[0] for e in exp_ids]),
            "rounds": np.array([int(e.split("/")[1][1:]) for e in exp_ids]),
            "features": [pair_differences(z[f"e{i}"], panel) for i in range(len(exp_ids))],
            "D": D.loc[keep, keep],
            "lineage": pd.read_csv(folder / "autocog_revisions.csv")}


# ---------------------------------------------------------------------------
# Drawing.
# ---------------------------------------------------------------------------


def _map_axes(ax, xy: np.ndarray, pad: float = 0.07) -> None:
    """One scale on both axes, so distances can be read; no ticks."""
    lo, hi = xy.min(0), xy.max(0)
    fig, box = ax.figure, ax.get_position()
    size = np.array([box.width * fig.get_figwidth(), box.height * fig.get_figheight()])
    per_inch = ((hi - lo) / (size * (1 - 2 * pad))).max()
    mid, half = (lo + hi) / 2, per_inch * size / 2
    ax.set_xlim(mid[0] - half[0], mid[0] + half[0])
    ax.set_ylim(mid[1] - half[1], mid[1] + half[1])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#C8CFD4")
        s.set_linewidth(0.6)


def _scale_bar(ax, length: float, text: str) -> None:
    from matplotlib.transforms import blended_transform_factory
    x0 = ax.get_xlim()[1] - 0.05 * np.ptp(ax.get_xlim()) - length
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot([x0, x0 + length], [0.045, 0.045], color=GREY, lw=1.1, transform=tr,
            solid_capstyle="butt")
    ax.text(x0 + length / 2, 0.062, text, transform=tr, ha="center", va="bottom", fontsize=6.5,
            color=GREY)


def draw_models(ax, D: pd.DataFrame, lineage: pd.DataFrame, labels: dict[str, str]) -> dict:
    xy, var = classical_mds(D.to_numpy())
    pos = dict(zip(D.index, xy))
    _map_axes(ax, xy)
    for _, r in lineage.iterrows():
        a, b = pos[r.killed], pos[r.replacement]
        ax.annotate("", b, a, zorder=2, arrowprops=dict(
            arrowstyle="-|>,head_width=0.13,head_length=0.26", color="#8A949C", lw=0.8,
            shrinkA=2.5, shrinkB=2.5, connectionstyle="arc3,rad=0.12"))
    for m, (x, y) in pos.items():
        kind, name = m.split("/")
        if kind == "final":
            ax.scatter(x, y, marker="D", s=21, color=TEAM, edgecolor="white", lw=0.5, zorder=5)
            _label(ax, (x, y), labels[name], TEAM)
        elif name in SLOTS:
            text, face, edge = SLOTS[name]
            winner = name == "pi_7"
            ax.scatter(x, y, marker="s" if winner else "o", s=40 if winner else 25, color=face,
                       edgecolor=edge, lw=0.8, zorder=6)
            _label(ax, (x, y), text, edge, key=name, bold=winner)
        else:
            ax.scatter(x, y, s=16, color=GRAY, edgecolor="white", lw=0.5, zorder=4)
    _scale_bar(ax, 0.1, "0.1")
    return {"variance_2d": float(var), "stress": float(kruskal_stress(D.to_numpy(), xy))}


def _label(ax, at, text, color, key=None, bold=False) -> None:
    dx, dy, ha, leader = LABEL_AT.get(key or text, (0, 7, "center", False))
    ax.annotate(text, at, xytext=(dx, dy), textcoords="offset points", fontsize=7, color=color,
                fontweight="bold" if bold else "normal", linespacing=0.95, zorder=7, ha=ha,
                va="center", arrowprops=dict(arrowstyle="-", color=color, lw=0.5, shrinkA=0,
                                             shrinkB=3) if leader else None)


def draw_experiments(ax, X: np.ndarray, teams: np.ndarray, rounds: np.ndarray,
                     bar: float = 0.2) -> dict:
    D = euclidean_distances(X)
    xy, var = classical_mds(D)
    _map_axes(ax, xy)
    own = teams == AUTOCOG
    ax.scatter(*xy[~own].T, marker="D", s=7, facecolor=TEAM, edgecolor="none", alpha=0.35,
               zorder=2)
    ax.scatter(*xy[own].T, marker="s", s=44, color=SAND, edgecolor=OCHRE, lw=0.8, zorder=4)
    for (x, y), r in zip(xy[own], rounds[own]):
        ax.text(x, y, str(r + 1), ha="center", va="center_baseline", fontsize=6, color=INK,
                fontweight="bold", zorder=5)
    _scale_bar(ax, bar, f"{bar:g}")
    return {"variance_2d": float(var), "stress": float(kruskal_stress(D, xy))}


def draw_exploration(axes, table: pd.DataFrame) -> None:
    y = np.arange(len(table))[::-1]
    for ax, c, title in ((axes[0], "spread", "Spread within\nteam"),
                         (axes[1], "nearest", "Distance to nearest\nother team")):
        for yi, r in zip(y, table.itertuples()):
            own = r.team == AUTOCOG
            col = OCHRE if own else TEAM
            ax.scatter(getattr(r, c + "_full"), yi, marker="s" if own else "D", s=15,
                       facecolor="none", edgecolor=col, lw=0.7, alpha=0.45, zorder=2)
            lo, hi = getattr(r, c + "_lo"), getattr(r, c + "_hi")
            ax.plot([lo, hi], [yi, yi], color=col, lw=1.1, zorder=3)
            ax.scatter(getattr(r, c), yi, marker="s" if own else "D", s=34 if own else 20,
                       color=SAND if own else TEAM, edgecolor=OCHRE if own else "white",
                       lw=0.8 if own else 0.4, zorder=4)
        ax.set_ylim(-0.6, len(table) - 0.4)
        top = np.nanmax(table[[c + "_hi", c + "_full"]].to_numpy())
        ax.set_xlim(0, top * 1.12)
        ax.set_yticks(y)
        ax.set_yticklabels(table.team if ax is axes[0] else [])
        for lab, t in zip(ax.get_yticklabels(), table.team):
            lab.set_color(OCHRE if t == AUTOCOG else TEAM)
            lab.set_fontweight("bold" if t == AUTOCOG else "normal")
        ax.set_title(title, fontsize=7.2, color=GREY, pad=3)
        ax.tick_params(axis="y", length=0, labelsize=7)
        ax.tick_params(axis="x", length=2, width=0.6, labelsize=6.5, colors=GREY)
        ax.locator_params(axis="x", nbins=3)
        ax.grid(axis="x", color="#D6DFE5", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#C8CFD4")


def style() -> None:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "text.color": INK, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "autocog"})


def heading(fig, x: float, letter: str, title: str, sub: str, y: float = 0.965) -> None:
    w = fig.get_figwidth()
    fig.text(x, y, letter, fontsize=10.5, fontweight="bold", va="center")
    fig.text(x + 0.18 / w, y, title, fontsize=8.6, fontweight="bold", va="center")
    fig.text(x + 0.18 / w, y - 0.056, sub, fontsize=7, color=GREY, va="center")


_LEGEND = dict(loc="lower left", ncol=2, fontsize=6.6, frameon=False, handletextpad=0.1,
               columnspacing=0.8)


def _legend_pair(fig, x: float, own: str = "AutoCog (number = cycle)") -> None:
    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([], [], ls="", mew=0.8, marker="s", color=SAND, mec=OCHRE, ms=6, label=own),
        Line2D([], [], ls="", marker="D", color=TEAM, mec="white", ms=4.6, label="Research team")],
        bbox_to_anchor=(x, -0.005), **_LEGEND)


def _legend_size(fig) -> None:
    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([], [], ls="", marker="D", color=TEAM, mec="white", ms=4.6, label="Size-matched"),
        Line2D([], [], ls="", mew=0.8, marker="D", mfc="none", mec=TEAM, ms=3.6, alpha=0.5,
               label="Full designs")], bbox_to_anchor=(0.74, -0.005), **_LEGEND)


def _save(fig, out_base: Path) -> None:
    import matplotlib.pyplot as plt
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for suffix, k in ((".pdf", {"metadata": {"CreationDate": None}}),
                      (".svg", {"metadata": {"Date": None}}), (".png", {"dpi": 600})):
        fig.savefig(out_base.with_suffix(suffix), facecolor="white", **k)
    plt.close(fig)


def draw_figure(a: dict, table: pd.DataFrame, labels: dict[str, str], out_base: Path) -> dict:
    style()
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(178 * MM, 74 * MM))
    axA = fig.add_axes([0.008, 0.11, 0.355, 0.75])
    axB = fig.add_axes([0.383, 0.11, 0.285, 0.75])
    axC = [fig.add_axes([0.752, 0.18, 0.112, 0.59]), fig.add_axes([0.880, 0.18, 0.112, 0.59])]
    info = {"models": draw_models(axA, a["D"], a["lineage"], labels),
            "experiments": draw_experiments(axB, np.stack([f.mean(0) for f in a["features"]]),
                                            a["teams"], a["rounds"])}
    draw_exploration(axC, table)
    heading(fig, 0.008, "A", "Models", "Closer = more similar predicted choices")
    heading(fig, 0.383, "B", "Experiments", "Closer = separate the same models")
    heading(fig, 0.690, "C", "Experiment diversity", "Distance in the space of B")

    _legend_pair(fig, 0.0, "AutoCog's final model")
    _legend_pair(fig, 0.375)
    _legend_size(fig)
    _save(fig, out_base)
    return info


def neutral_features(package: Path, exp_ids: list[str]) -> list[np.ndarray]:
    """design_space.py's trial embedding of every experiment, one row per pair."""
    from scripts.compare_teams import discover_teams, load_experiments
    from scripts.design_space import Embedding

    exps = {e.exp_id: e for e in load_experiments(package, discover_teams(package))}
    emb = Embedding(n_features=512, sigma=0.5, seed=0)
    return [emb.trial_features(e.validities, e.A, e.B, e.rating_max)
            for e in (exps[i] for i in exp_ids)]


def draw_ranks(ax, d: pd.DataFrame, labels: dict[str, str]) -> None:
    """Mean diversity and representativeness ranks with 95% intervals;
    dashed lines mark the mean of the matched random designs."""
    from scripts.design_space import group_means

    g = group_means(d, ["div_rank", "repr_rank"]).set_index("group")
    at = {"AutoCog": (8, -8, "left"), "Team 1": (-6, 0, "right"), "Team 2": (2, 9, "left"),
          "Team 3": (6, -7, "left"), "Team 4": (-5, 6, "right"), "Team 5": (8, 7, "left")}
    for name, r in g.iterrows():
        if name.startswith("Random"):
            kw = dict(color=GREY, lw=0.7, ls=(0, (3, 2)), alpha=0.7, zorder=1)
            ax.axvline(r.div_rank, **kw)
            ax.axhline(r.repr_rank, **kw)
            ax.text(r.div_rank + 0.02, 0.03, "Random designs", fontsize=6.6, color=GREY)
        elif name in labels:
            own = name == AUTOCOG
            col = OCHRE if own else TEAM
            ax.errorbar(r.div_rank, r.repr_rank, xerr=r.div_rank_ci, yerr=r.repr_rank_ci,
                        fmt="none", ecolor=col, elinewidth=0.7, alpha=0.6, zorder=2)
            ax.scatter(r.div_rank, r.repr_rank, marker="s" if own else "D", s=40 if own else 20,
                       color=SAND if own else TEAM, edgecolor=OCHRE if own else "white", lw=0.8,
                       zorder=4)
            dx, dy, ha = at.get(labels[name], (5, 5, "left"))
            ax.annotate(labels[name], (r.div_rank, r.repr_rank), xytext=(dx, dy), ha=ha,
                        textcoords="offset points", fontsize=7, color=col, va="center", zorder=5,
                        fontweight="bold" if own else "normal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Trial diversity (percentile rank)", fontsize=7, color=GREY, labelpad=2)
    ax.set_ylabel("Representativeness (percentile rank)", fontsize=7, color=GREY, labelpad=2)
    _plain(ax)


def _plain(ax) -> None:
    ax.tick_params(length=2, width=0.6, labelsize=6.5, colors=GREY)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax.spines[s].set_color("#C8CFD4")


def draw_neutral(a: dict, design: pd.DataFrame, feats: list[np.ndarray], table: pd.DataFrame,
                 labels: dict[str, str], out_base: Path) -> dict:
    style()
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(178 * MM, 74 * MM))
    axA = fig.add_axes([0.055, 0.13, 0.30, 0.72])
    axB = fig.add_axes([0.400, 0.11, 0.272, 0.75])
    axC = [fig.add_axes([0.752, 0.18, 0.112, 0.59]), fig.add_axes([0.880, 0.18, 0.112, 0.59])]
    draw_ranks(axA, design, labels)
    info = draw_experiments(axB, np.stack([f.mean(0) for f in feats]), a["teams"], a["rounds"],
                            bar=0.1)
    draw_exploration(axC, table)
    heading(fig, 0.008, "A", "Trials shown", "Ranked against random designs of the same format")
    heading(fig, 0.400, "B", "Experiments", "Closer = show similar trials")
    heading(fig, 0.690, "C", "Experiment diversity", "Distance in the space of B")
    _legend_pair(fig, 0.392)
    _legend_size(fig)
    _save(fig, out_base)
    return info


LLMS = {"gemini-3.1-pro-preview": ("Gemini 3.1 Pro", NEUTRAL_HARMONY["terracotta"]),
        "claude-opus-5": ("Opus 5", NEUTRAL_HARMONY["slate"]),
        "gpt-5.6-sol": ("GPT-5.6", NEUTRAL_HARMONY["sage"]),
        "deepseek-deepseek-v4-pro-0813": ("DeepSeek V4 Pro", "#5B9BC8"),   # gold is AutoCog's
        "z-ai-glm-5.3": ("GLM-5.3", GRAY)}
TARGETS = {"single_cue": ("Single cue", "o"), "anti_majority": ("Anti-majority", "^"),
           "take_the_worst": ("Take-the-worst", "v"), "ttb+wadd": ("Study 1 (human data)", "P")}


def draw_llms(folder: Path, labels: dict[str, str], out_base: Path) -> dict:
    """Recovery-run models (A) and proposed experiments (B) beside the teams'."""
    style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    D = pd.read_csv(folder / "theory_distances_fit_runs.csv", index_col=0)
    keep = [m for m in D.index if m.startswith(("llm/", "final/")) and "+lapse" not in m]
    D = D.loc[keep, keep]
    fig = plt.figure(figsize=(178 * MM, 84 * MM))
    axA, axB = fig.add_axes([0.008, 0.18, 0.47, 0.69]), fig.add_axes([0.522, 0.18, 0.47, 0.69])
    xy, var = classical_mds(D.to_numpy())
    info = {"models": {"variance_2d": float(var), "stress": float(kruskal_stress(D.to_numpy(), xy))}}
    _map_axes(axA, xy)
    for m, (x, y) in zip(keep, xy):
        part = m.split("/")
        if part[0] == "llm":
            axA.scatter(x, y, s=20, marker=TARGETS[part[2]][1], color=LLMS[part[1]][1],
                        edgecolor="white", lw=0.4, alpha=0.9, zorder=3)
        else:
            own = part[1] == AUTOCOG
            axA.scatter(x, y, s=40 if own else 24, marker="s" if own else "D",
                        color=SAND if own else TEAM, edgecolor=OCHRE if own else "white", lw=0.7,
                        zorder=6 if own else 5)
    _scale_bar(axA, 0.1, "0.1")

    d = pd.read_csv(folder / "run_designs.csv")
    finals = {AUTOCOG} | set(labels)
    cols = [c for c in d.columns if c.startswith("disc_") and set(c[5:].split("|")) <= finals]
    E = euclidean_distances(d[cols].to_numpy())
    xy, var = classical_mds(E)
    info["experiments"] = {"variance_2d": float(var), "stress": float(kruskal_stress(E, xy))}
    _map_axes(axB, xy, pad=0.05)
    team = (d.source == "team").to_numpy()
    own = team & d.exp_id.str.startswith(AUTOCOG + "/").to_numpy()
    axB.scatter(*xy[team & ~own].T, marker="D", s=6, color=TEAM, alpha=0.35, lw=0, zorder=3)
    axB.scatter(*xy[own].T, marker="s", s=22, color=SAND, edgecolor=OCHRE, lw=0.7, zorder=5)
    for (llm, fam), g in d[~team].groupby(["llm", "family"]):
        axB.scatter(*xy[g.index].T, marker=TARGETS[fam][1], s=9, color=LLMS[llm][1], alpha=0.6,
                    lw=0, zorder=4)
    _scale_bar(axB, 0.2, "0.2")
    near = E[np.ix_(~team, team & ~own)].min(1)
    info["nearest_team_exp"] = {n: float(np.median(near[(d.llm[~team] == k).to_numpy()]))
                                for k, (n, _) in LLMS.items() if (d.llm == k).any()}

    heading(fig, 0.008, "A", "Models", "Closer = more similar predicted choices", y=0.97)
    heading(fig, 0.522, "B", "Experiments", "Closer = separate the same models", y=0.97)
    kw = dict(ls="", mew=0.6)
    row1 = [Line2D([], [], marker="s", color=SAND, mec=OCHRE, ms=5.5, label="AutoCog (Study 2)", **kw),
            Line2D([], [], marker="D", color=TEAM, mec="white", ms=4.6, label="Research team", **kw)]
    row1 += [Line2D([], [], marker="o", color=c, mec="white", ms=5.5, label=n, **kw)
             for n, c in LLMS.values()]
    row2 = [Line2D([], [], marker=m, mfc="none", mec=GREY, ms=4.6, label=n, **kw)
            for n, m in TARGETS.values()]
    for handles, y in ((row1, 0.065), (row2, -0.005)):
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, y), ncol=len(handles),
                   fontsize=6.6, frameon=False, handletextpad=0.1, columnspacing=0.9,
                   title=None)
    _save(fig, out_base)
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--package", type=Path, required=True, help="corrected teams package")
    ap.add_argument("--design", type=Path, help="design_space.py output folder")
    ap.add_argument("--runs-analysis", type=Path, help="compare_teams.py --runs output folder")
    ap.add_argument("--n-rep", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    a = load_analysis(args.analysis)
    labels = team_labels(a["teams"], args.package)

    def control(features: list[np.ndarray], name: str) -> pd.DataFrame:
        t = size_control(features, a["teams"], n_rep=args.n_rep, seed=args.seed)
        t = t.assign(team=t.team.map(labels))
        t = t.sort_values("team", key=lambda s: s != AUTOCOG, kind="stable")
        t.round(4).to_csv(args.out / name, index=False)
        print(t.round(3).to_string(index=False))
        return t

    args.out.mkdir(parents=True, exist_ok=True)
    table = control(a["features"], "team_similarity_exploration.csv")
    info = draw_figure(a, table, labels, args.out / "FigureModelSimilarity")
    if args.design:
        feats = neutral_features(args.package, a["exp_ids"])
        design = pd.read_csv(args.design / "design_space_experiments.csv")
        info["neutral"] = draw_neutral(a, design, feats, control(feats, "neutral_exploration.csv"),
                                       labels, args.out / "FigureSNeutral")
    if args.runs_analysis:
        r = draw_llms(args.runs_analysis, labels, args.out / "FigureSLLMs")
        info |= {f"llm {k}": v for k, v in r.items()}
    for k, v in info.items():
        print(k, {n: round(x, 3) for n, x in v.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

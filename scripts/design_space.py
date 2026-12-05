"""A theory-neutral design space: experiments as samples of trials.

The experiment maps in `compare_teams.py` place an experiment by which
models it separates, so they depend on the models chosen. Here an
experiment is only the set of trials it shows, in the spirit of Dubova,
Moskvichev & Zollman (2026, Collective Intelligence 5(1), Fig. 4), who
compare experimentation strategies by the diversity and the
representativeness of the samples they collect.

Trials. A trial is a pair of options rated by k experts with validities v.
It is represented as a bag of cues, each (2(v - 0.5), (b - a)/R,
(a + b)/2R) with R the top of the rating scale, plus a bag of ordered cue
pairs ((v_i, d_i), (v_j, d_j)), which keeps which cues agree or conflict.
Two trials are compared with a Gaussian kernel averaged over their bags
(the mean of the cue and cue-pair kernels), made symmetric under swapping
A and B. Nothing here names a strategy; the assumptions are that experts
are exchangeable given their validities and that ratings compare across
scales once divided by R. The kernel is computed with random Fourier
features, so each trial is a vector and distances are Euclidean.

Measures per experiment
  diversity           mean pairwise distance between its trials
                      (Dubova et al.'s within-agent sampling variability)
  representativeness  mean log similarity of its trials to random designs
                      of the same format (k experts, scale R): a kernel
                      density under the reference (their log-likelihood
                      under the ground truth). In this task the
                      experimenter sets the stimuli, so the reference has
                      to be chosen: here it is uniform over valid designs
                      (validities U[0.5, 1], ratings uniform on 0..R, the
                      two options never identical).
  mmd_ref             distance between the experiment's mean embedding
                      and the reference's (lower = closer to random)

Both are compared with `--n-random` random designs of the same format and
size: `*_rel` = value - mean over the random designs. One extra random
design per experiment joins the ranking as "Random (matched)". Ranks are
percentiles over all experiments and random designs; the figure shows the
mean rank per team / LLM with 95% intervals.

Map: distances between experiments' mean embeddings (MMD), classical MDS.
With `--profiles` (compare_teams' run_designs.csv or experiments.csv), a
Mantel test against the discrimination-profile distances.

Usage (from the repo root):
    .venv/bin/python scripts/design_space.py --package PKG --out OUT \\
        [--runs results/recovery*/single_cue/noise=0.0/*_run* ...] \\
        [--profiles OUT_TEAMS/run_designs.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compare_experiments import (classical_mds, euclidean_distances,  # noqa: E402
                                         kruskal_stress, mantel)
from scripts.compare_teams import (AUTOCOG, _team_colours, discover_teams,  # noqa: E402
                                   load_experiments, load_run_designs, resolve_package)

RANDOM = "Random (matched)"
_CHUNK = 4_000_000          # floats per block when embedding cue pairs


# ---------------------------------------------------------------------------
# 1. Trial embedding.
# ---------------------------------------------------------------------------


class Embedding:
    """Random Fourier features for the swap-symmetric bag-of-cues kernel."""

    def __init__(self, n_features: int = 512, sigma: float = 0.5, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.D = n_features
        self.W1 = rng.normal(0, 1 / sigma, (3, n_features))
        self.b1 = rng.uniform(0, 2 * np.pi, n_features)
        self.W2 = rng.normal(0, 1 / sigma, (4, n_features))
        self.b2 = rng.uniform(0, 2 * np.pi, n_features)

    def _rff(self, X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.sqrt(2 / self.D) * np.cos(X @ W + b)

    def _one_side(self, w: np.ndarray, d: np.ndarray, m: np.ndarray) -> np.ndarray:
        P, k = d.shape
        cue = np.stack([np.broadcast_to(w, d.shape), d, m], -1)            # P, k, 3
        f1 = self._rff(cue, self.W1, self.b1).mean(1)
        i, j = np.where(~np.eye(k, dtype=bool))
        f2 = np.empty((P, self.D))
        step = max(1, _CHUNK // max(1, len(i) * self.D))
        for s in range(0, P, step):
            dd = d[s:s + step]
            pair = np.stack([np.broadcast_to(w[i], dd[:, i].shape), dd[:, i],
                             np.broadcast_to(w[j], dd[:, j].shape), dd[:, j]], -1)
            f2[s:s + step] = self._rff(pair, self.W2, self.b2).mean(1)
        return np.hstack([f1, f2]) / np.sqrt(2)

    def trial_features(self, v, A, B, rating_max) -> np.ndarray:
        """(n_pairs, 2D) features; F_t . F_u approximates the kernel."""
        A, B = np.asarray(A, float), np.asarray(B, float)
        w = 2 * (np.asarray(v, float) - 0.5)
        d, m = (B - A) / rating_max, (A + B) / (2 * rating_max)
        return (self._one_side(w, d, m) + self._one_side(w, -d, m)) / 2


def random_design(rng: np.random.Generator, *, n_experts: int, n_pairs: int,
                  rating_max: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A uniform random valid design: validities U[0.5, 1], integer ratings
    uniform on 0..rating_max, the two options never identical."""
    v = rng.uniform(0.5, 1.0, n_experts)
    A = rng.integers(0, rating_max + 1, (n_pairs, n_experts))
    B = rng.integers(0, rating_max + 1, (n_pairs, n_experts))
    same = np.all(A == B, axis=1)
    while same.any():
        B[same] = rng.integers(0, rating_max + 1, (int(same.sum()), n_experts))
        same = np.all(A == B, axis=1)
    return v, A.astype(float), B.astype(float)


# ---------------------------------------------------------------------------
# 2. Measures.
# ---------------------------------------------------------------------------


def diversity(F: np.ndarray) -> float:
    """Mean pairwise distance between the rows of F."""
    if len(F) < 2:
        return 0.0
    D = euclidean_distances(F)
    return float(D[np.triu_indices(len(F), 1)].mean())


def representativeness(F: np.ndarray, mu_ref: np.ndarray, floor: float = 1e-6) -> float:
    """Mean log kernel density of the trials under the reference."""
    return float(np.mean(np.log(np.maximum(F @ mu_ref, floor))))


def mmd(F: np.ndarray, mu_ref: np.ndarray) -> float:
    return float(np.linalg.norm(F.mean(0) - mu_ref))


def percentile_rank(x: np.ndarray) -> np.ndarray:
    """(rank - 0.5) / n, ties averaged: in (0, 1)."""
    from scipy.stats import rankdata

    return (rankdata(x) - 0.5) / len(x)


def group_means(df: pd.DataFrame, cols: list[str], by: str = "group") -> pd.DataFrame:
    """Mean per group with a 95% normal interval half-width (NaN for n = 1)."""
    g = df.groupby(by, sort=False)
    out = g[cols].mean()
    for c in cols:
        out[f"{c}_ci"] = 1.96 * g[c].std(ddof=1) / np.sqrt(g[c].count())
    out["n"] = g.size()
    return out.reset_index()


# ---------------------------------------------------------------------------
# 3. Plots.
# ---------------------------------------------------------------------------


def _group_colours(groups: list[str], teams: list[str]) -> dict[str, str]:
    from scripts.compare_models import LLM_LABELS, llm_styles

    col = _team_colours(teams)
    by_label = {lab: llm for llm, lab in LLM_LABELS.items()}
    llms = [by_label.get(g, g) for g in groups if g not in col and g != RANDOM]
    styles = llm_styles(llms)
    for g in groups:
        if g in col:
            continue
        col[g] = "#222222" if g == RANDOM else styles[by_label.get(g, g)][0]
    return col


def plot_fig4(groups: pd.DataFrame, teams: list[str], out_base: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = _group_colours(list(groups.group), teams)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.axhline(0.5, color="#dddddd", lw=0.8, zorder=0)
    ax.axvline(0.5, color="#dddddd", lw=0.8, zorder=0)
    for r in groups.itertuples():
        team = r.group in teams
        ax.errorbar(r.repr_rank, r.div_rank, xerr=r.repr_rank_ci, yerr=r.div_rank_ci,
                    fmt="s" if team else ("D" if r.group == RANDOM else "o"), ms=8,
                    color=col[r.group], ecolor=col[r.group], elinewidth=1, alpha=0.9, zorder=3)
        ax.annotate(f"{r.group} ({r.n})", (r.repr_rank, r.div_rank), xytext=(7, 5),
                    textcoords="offset points", fontsize=8.5, color="#222222")
    ax.set_xlabel("Representativeness of trials (percentile rank)")
    ax.set_ylabel("Within-experiment diversity of trials (percentile rank)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Experiments as samples of trials, relative to random designs of the same "
                 "format\nMean rank per team / LLM, 95% intervals; squares: human teams and "
                 "AutoCog,\ncircles: the paper's LLM runs, diamond: matched random designs",
                 fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".png"), dpi=160)
    fig.savefig(out_base.with_suffix(".svg"))
    plt.close(fig)


def plot_map(coords: pd.DataFrame, stats: dict, teams: list[str], out_base: Path,
             title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(dict.fromkeys(coords.group))
    col = _group_colours(groups, teams)
    fig, ax = plt.subplots(figsize=(9.5, 7))
    counts = coords.group.value_counts()
    for g in sorted(groups, key=lambda g: -counts[g]):
        d = coords[coords.group == g]
        small = counts[g] <= 20
        ax.scatter(d.x, d.y, s=50 if small else 14, marker="s" if g in teams else "o",
                   color=col[g], alpha=0.9 if small else 0.55,
                   edgecolor="white" if small else "none", lw=0.5, label=f"{g} ({len(d)})",
                   zorder=4 if small else 2)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_xlabel("MDS 1")
    ax.set_ylabel("MDS 2")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{title}\n(distance between the experiments' trial distributions, MMD; "
                 f"classical MDS, 2-D share {stats['variance_2d']:.0%}, stress "
                 f"{stats['stress']:.2f})", fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".png"), dpi=160)
    fig.savefig(out_base.with_suffix(".svg"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Main.
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", type=Path, required=True, help="teams package folder or .zip")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="*", default=[], help="results/ run dirs (read only)")
    ap.add_argument("--profiles", type=Path, help="CSV with exp_id and disc_* columns, for Mantel")
    ap.add_argument("--n-random", type=int, default=10, help="random designs per experiment")
    ap.add_argument("--n-ref", type=int, default=2000, help="reference trials per format")
    ap.add_argument("--n-features", type=int, default=512)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    from scripts.compare_models import llm_label

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    root = resolve_package(args.package, out)
    teams = discover_teams(root)
    items = [(e, "team", e.team) for e in load_experiments(root, teams)]
    items += [(e, "run", llm_label(e.team)) for e in load_run_designs(list(args.runs))]
    print(f"{len(items)} experiments ({sum(s == 'team' for _, s, _ in items)} team, "
          f"{sum(s == 'run' for _, s, _ in items)} run)")

    emb = Embedding(args.n_features, args.sigma, args.seed)
    rng = np.random.default_rng(args.seed + 1)
    ref: dict[tuple[int, int], np.ndarray] = {}

    def mu_ref(k: int, R: int) -> np.ndarray:
        if (k, R) not in ref:
            v, A, B = random_design(rng, n_experts=k, n_pairs=args.n_ref, rating_max=R)
            ref[(k, R)] = emb.trial_features(v, A, B, R).mean(0)
        return ref[(k, R)]

    def measures(v, A, B, R) -> tuple[dict, np.ndarray]:
        F = emb.trial_features(v, A, B, R)
        mu = mu_ref(len(v), R)
        return ({"diversity": diversity(F), "repr": representativeness(F, mu),
                 "mmd_ref": mmd(F, mu)}, F.mean(0))

    rows, mus = [], []
    for e, source, group in items:
        k, R, P = len(e.validities), int(e.rating_max), len(e.n)
        m, mu = measures(e.validities, e.A, e.B, R)
        rand = [measures(*random_design(rng, n_experts=k, n_pairs=P, rating_max=R), R)[0]
                for _ in range(args.n_random)]
        base = {c: np.mean([r[c] for r in rand[1:]]) for c in m}
        meta = {"exp_id": e.exp_id, "family": e.family, "round": e.round, "n_experts": k,
                "rating_max": R, "n_pairs": P}
        for src, grp, vals in ((source, group, m), ("random", RANDOM, rand[0])):
            rows.append({**meta, "source": src, "group": grp, **vals,
                         **{f"{c}_rel": vals[c] - base[c] for c in m}})
        mus.append(mu)
    df = pd.DataFrame(rows)
    df["div_rank"] = percentile_rank(df.diversity_rel.to_numpy())
    df["repr_rank"] = percentile_rank(df.repr_rel.to_numpy())
    df.to_csv(out / "design_space_experiments.csv", index=False)
    groups = group_means(df, ["div_rank", "repr_rank", "diversity_rel", "repr_rel", "mmd_ref_rel"])
    groups.to_csv(out / "design_space_groups.csv", index=False)
    real = df[df.source != "random"].reset_index(drop=True)
    if (real.source == "run").any():
        group_means(real[real.source == "run"].assign(group=lambda d: d.group + " / " + d.family),
                    ["div_rank", "repr_rank"]).to_csv(out / "design_space_run_families.csv",
                                                      index=False)

    # Map: MMD between experiments.
    M = np.vstack(mus)
    D = euclidean_distances(M)
    ids = list(real.exp_id)
    pd.DataFrame(D, ids, ids).to_csv(out / "design_space_distances.csv")
    stats, frames = {}, []
    team_idx = np.flatnonzero(real.source == "team")
    spaces = {"all": np.arange(len(ids))}
    if len(team_idx) < len(ids):
        spaces["teams"] = team_idx
    for space, idx in spaces.items():
        Y, share = classical_mds(D[np.ix_(idx, idx)])
        stats[space] = {"space": space, "n": len(idx), "variance_2d": share,
                        "stress": kruskal_stress(D[np.ix_(idx, idx)], Y)}
        frames.append(pd.DataFrame({"exp_id": real.exp_id[idx].to_numpy(), "space": space,
                                    "group": real.group[idx].to_numpy(),
                                    "x": Y[:, 0], "y": Y[:, 1]}))
    coords = pd.concat(frames)
    coords.to_csv(out / "design_space_coords.csv", index=False)
    pd.DataFrame(stats.values()).to_csv(out / "design_space_mds.csv", index=False)

    mantel_rows = []
    if args.profiles:
        prof = pd.read_csv(args.profiles)
        cols = [c for c in prof.columns if c.startswith("disc_")]
        prof = prof.set_index("exp_id").loc[lambda p: p.index.isin(ids)]
        for space, idx in spaces.items():
            sub = [i for i in idx if ids[i] in prof.index]
            if len(sub) < 4:
                continue
            Dp = euclidean_distances(prof.loc[[ids[i] for i in sub], cols].to_numpy(float))
            r, p = mantel(D[np.ix_(sub, sub)], Dp, n_perm=499)
            mantel_rows.append({"space": space, "n": len(sub), "r": r, "p": p})
        pd.DataFrame(mantel_rows).to_csv(out / "design_space_mantel.csv", index=False)

    if not args.no_plots:
        plot_fig4(groups, teams, out / "design_space_fig4")
        plot_map(coords[coords.space == "all"], stats["all"], teams, out / "design_space_map",
                 "Experiments by the trials they show (theory-neutral)")
        if "teams" in stats:
            plot_map(coords[coords.space == "teams"], stats["teams"], teams,
                     out / "design_space_map_teams", "Team experiments by the trials they show")

    pd.set_option("display.width", 200)
    print("\nMean percentile rank per group (relative to matched random designs):")
    print(groups.round(3).to_string(index=False))
    print("\nMDS:")
    print(pd.DataFrame(stats.values()).round(3).to_string(index=False))
    if mantel_rows:
        print("\nMantel (neutral MMD vs discrimination profile):")
        print(pd.DataFrame(mantel_rows).round(3).to_string(index=False))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""A theory-neutral design space for XSL experiments, plus the per-group
exploration measures of `scripts/compare_teams.py`.

`scripts/xsl/compare_theories.py` places an experiment by which theories it
separates (its disagreement profile), so the map depends on the theories.
Here, as in `scripts/design_space.py` (after Dubova, Moskvichev & Zollman,
2026, Fig. 4), an experiment is only the sample of test items it collects,
each described by the training history of its word. Nothing here names a
mechanism.

Items. A test item is its word's history in the training sequence, plus the
test format, as 10 size-free features in [0, 1]:

  freq        log(1 + exposures) / log(1 + 20)
  ambiguity   1 - 1 / (mean objects on screen when the word is heard)
  word_load   1 - 1 / (mean words heard on those trials)
  spurious    max over foils of (foil co-occurrences / exposures);
              1 = some foil always co-occurs with the word
  cd          contextual diversity: distinct foils / foil slots
              (1 = never the same foil twice; 1 with no foils)
  unclaimed   share of co-present foils that are no co-present word's
              referent (extra or novel objects; 0 in a symmetric design)
  first, last position of the first / last exposure, / (n_trials - 1)
  spacing     mean gap between exposures / n_trials (0 for one exposure)
  afc         1 - 1 / (test candidates)

Word i's referent is object i (sorted labels) when a condition has no
explicit test, as in the scorer; otherwise the test item's `correct`. Items
are compared with a Gaussian kernel (`--sigma`); everything is computed
exactly, as experiments have at most a few hundred items.

Measures per experiment (as in design_space.py)
  diversity           mean pairwise RKHS distance between its items
  representativeness  mean log kernel density of its items under random
                      designs of the same format
  mmd_ref             MMD between the experiment and that reference

The format is the experiment's own skeleton: vocabulary, the number of words
and objects on each trial, and the test format. A random design keeps it and
draws, on each trial, the words uniformly without replacement, shows their
referents, and fills any extra object slots uniformly with objects not yet
on screen. `*_rel` = value - mean over `--n-random` matched random designs;
one more joins the ranking as "Random (matched)". Ranks are percentiles over
all experiments and random designs.

Groups. Corpus conditions by experiment family (filt, freq369,
temporal_contiguity, other), the Phase 3 designs by the theory pair they
were built for. Per group, as `compare_teams.team_exploration`: spread
(mean pairwise distance), novelty (distance of each later experiment to
the nearest earlier one: Phase 3 queue order; corpus conditions have no
order) and distance to the nearest experiment of another group, in both the
neutral space and the disagreement-profile space.

Map: MMD between experiments, classical MDS. Mantel test (Spearman) between
the neutral distances and the disagreement-profile distances, recomputed from
`compare_theories`' predictions.npz.

Outputs under `--out` (default results/xsl/design_space): items.csv,
experiments.csv, groups.csv, exploration.csv, distances.csv, coords.csv,
mds.csv, mantel.csv, design_space_fig4.png/svg, design_space_map.png/svg.

    .venv/bin/python scripts/xsl/design_space.py
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_experiments import (classical_mds, euclidean_distances,  # noqa: E402
                                         kruskal_stress, mantel)
from scripts.design_space import group_means, percentile_rank  # noqa: E402
from scripts.xsl.compare_theories import experiment_profiles, load_designs  # noqa: E402
from src.xsl.corpus import Condition, MAFCTest, load_corpus  # noqa: E402
from src.xsl.fitting import experiment_family  # noqa: E402

RESULTS = ROOT / "results/xsl"
RANDOM = "Random (matched)"
FEATURES = ["freq", "ambiguity", "word_load", "spurious", "cd", "unclaimed",
            "first", "last", "spacing", "afc"]
MAX_FREQ = 20


# ---------------------------------------------------------------------------
# 1. Items.
# ---------------------------------------------------------------------------


def test_items(c: Condition) -> list[tuple]:
    """(word, correct object, n candidates) per test item."""
    if c.test is None:
        return [(w, o, len(c.objects)) for w, o in zip(c.words, c.objects)]
    correct = c.test.correct or c.test.words
    return [(w, k, len(os)) for w, k, os in zip(c.test.words, correct, c.test.objects)]


def referents(c: Condition) -> dict:
    """Word -> its referent: from the test where it says, else the sorted pairing."""
    ref = {w: o for w, o in zip(c.words, c.objects)} if len(c.words) <= len(c.objects) else {}
    for w, o, _ in test_items(c):
        ref[w] = o
    return ref


def item_features(c: Condition) -> np.ndarray:
    """(n_items, 10) features of each test item's word history."""
    T = c.n_trials
    ref = referents(c)
    rows = []
    for w, o, k in test_items(c):
        hits = [t for t, ws in enumerate(c.train_words) if w in ws]
        n = len(hits)
        if n == 0:
            rows.append([0, 0, 0, 0, 1, 0, 0, 0, 0, 1 - 1 / k])
            continue
        n_obj = [len(c.train_objects[t]) for t in hits]
        n_words = [len(c.train_words[t]) for t in hits]
        foils: dict = {}
        unclaimed = slots = 0
        for t in hits:
            claimed = {ref.get(x) for x in c.train_words[t]}
            for x in c.train_objects[t]:
                if x == o:
                    continue
                foils[x] = foils.get(x, 0) + 1
                slots += 1
                unclaimed += x not in claimed
        span = max(T - 1, 1)
        rows.append([
            np.log1p(n) / np.log1p(MAX_FREQ),
            1 - 1 / np.mean(n_obj),
            1 - 1 / np.mean(n_words),
            max(foils.values()) / n if foils else 0.0,
            len(foils) / slots if slots else 1.0,
            unclaimed / slots if slots else 0.0,
            hits[0] / span,
            hits[-1] / span,
            float(np.mean(np.diff(hits))) / T if n > 1 else 0.0,
            1 - 1 / k,
        ])
    return np.clip(np.asarray(rows, float), 0, None)


def random_like(c: Condition, rng: np.random.Generator) -> Condition:
    """A random design of the same format: the same vocabulary, trial sizes and
    test format; words drawn uniformly per trial, their referents shown, extra
    object slots filled with objects not yet on screen."""
    ref = referents(c)
    words, objects = list(c.words), list(c.objects)
    tw, to = [], []
    for ws, os in zip(c.train_words, c.train_objects):
        kw, ko = len(ws), len(os)
        pick = [words[i] for i in rng.choice(len(words), kw, replace=False)]
        shown = [ref[w] for w in pick if w in ref][:ko]
        rest = [x for x in objects if x not in shown]
        shown += [rest[i] for i in rng.choice(len(rest), ko - len(shown), replace=False)]
        tw.append(tuple(pick))
        to.append(tuple(shown))
    test = c.test
    if test is not None:
        # keep every item's word and candidate count; candidates = referent + random others
        cands = []
        for w, k, os in zip(test.words, test.correct or test.words, test.objects):
            others = [x for x in objects if x != k]
            cands.append((k, *[others[i] for i in rng.choice(len(others), len(os) - 1, replace=False)]))
        test = MAFCTest(words=test.words, objects=tuple(cands), correct=test.correct or test.words)
    return Condition(label=f"{c.label}~random", condition=c.condition, train_words=tuple(tw),
                     train_objects=tuple(to), test=test)


# ---------------------------------------------------------------------------
# 2. Kernel measures (exact).
# ---------------------------------------------------------------------------


def gram(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    d2 = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma ** 2))


def diversity(X: np.ndarray, sigma: float) -> float:
    """Mean pairwise RKHS distance, sqrt(2 - 2 k), between the rows of X."""
    if len(X) < 2:
        return 0.0
    K = gram(X, X, sigma)
    iu = np.triu_indices(len(X), 1)
    return float(np.sqrt(np.maximum(2 - 2 * K[iu], 0)).mean())


def representativeness(X: np.ndarray, R: np.ndarray, sigma: float, floor: float = 1e-6) -> float:
    return float(np.mean(np.log(np.maximum(gram(X, R, sigma).mean(1), floor))))


def mmd(X: np.ndarray, Y: np.ndarray, sigma: float) -> float:
    v = gram(X, X, sigma).mean() + gram(Y, Y, sigma).mean() - 2 * gram(X, Y, sigma).mean()
    return float(np.sqrt(max(v, 0.0)))


def mmd_matrix(blocks: list[np.ndarray], sigma: float) -> np.ndarray:
    n = len(blocks)
    self_k = [gram(b, b, sigma).mean() for b in blocks]
    D = np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        v = self_k[i] + self_k[j] - 2 * gram(blocks[i], blocks[j], sigma).mean()
        D[i, j] = D[j, i] = np.sqrt(max(v, 0.0))
    return D


# ---------------------------------------------------------------------------
# 3. Exploration (compare_teams.team_exploration with optional order).
# ---------------------------------------------------------------------------


def exploration(D: np.ndarray, groups: np.ndarray, order: np.ndarray, space: str) -> pd.DataFrame:
    """Per group: spread, novelty vs earlier experiments (where ordered), and
    mean distance to the nearest experiment of another group."""
    rows = []
    for g in dict.fromkeys(groups):
        idx = np.flatnonzero(groups == g)
        oth = np.flatnonzero(groups != g)
        r = order[idx]
        nov = [D[i, idx[r < r[j]]].min() for j, i in enumerate(idx)
               if np.isfinite(r[j]) and (r < r[j]).any()]
        rows.append({"space": space, "group": g, "n": len(idx),
                     "spread": D[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)].mean()
                     if len(idx) > 1 else np.nan,
                     "novelty_vs_earlier": float(np.mean(nov)) if nov else np.nan,
                     "dist_to_nearest_other": float(D[np.ix_(idx, oth)].min(1).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Figures.
# ---------------------------------------------------------------------------

COLOURS = {"filt": "#7f7f7f", "freq369": "#8c564b", "temporal_contiguity": "#bcbd22",
           "other corpus": "#17becf", "xsl_14/inc_fazly": "#1f77b4",
           "kachergis/inc_fazly": "#d62728", "xsl_14/kachergis": "#9467bd", RANDOM: "#000000"}


def plot_fig4(groups: pd.DataFrame, out_base: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 5))
    placed: list[tuple[float, float]] = []
    for _, g in groups.sort_values("repr_rank", ascending=False).iterrows():
        c = COLOURS.get(g.group, "#444444")
        ax.errorbar(g.div_rank, g.repr_rank, xerr=g.get("div_rank_ci", np.nan),
                    yerr=g.get("repr_rank_ci", np.nan), fmt="o", color=c, ms=8, capsize=3)
        # a label close to one already placed goes below its point instead
        near = any(abs(g.div_rank - x) < .2 and abs(g.repr_rank - y) < .05 for x, y in placed)
        ax.annotate(f"{g.group} ({int(g.n)})", (g.div_rank, g.repr_rank), xytext=(6, -12 if near else 4),
                    textcoords="offset points", fontsize=8)
        placed.append((g.div_rank, g.repr_rank))
    ax.axhline(.5, color="#ccc", lw=.8, zorder=0)
    ax.axvline(.5, color="#ccc", lw=.8, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("diversity (percentile rank, relative to matched random designs)")
    ax.set_ylabel("representativeness (percentile rank)")
    ax.set_title("XSL experiments: diversity vs representativeness", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{out_base}.{ext}", dpi=160)
    plt.close(fig)


def plot_map(coords: pd.DataFrame, stats: dict, out_base: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5.6))
    for g, d in coords.groupby("group", sort=False):
        design = not d.kind.eq("corpus").any()
        ax.scatter(d.x, d.y, s=60 if design else 34, marker="D" if design else "o",
                   color=COLOURS.get(g, "#444"), label=g, edgecolor="white", lw=.6, zorder=3)
    for _, r in coords[coords.kind == "design"].iterrows():
        ax.annotate(r.exp_id.replace("_", " ")[:28], (r.x, r.y), xytext=(4, 3),
                    textcoords="offset points", fontsize=6.5)
    ax.set_title(f"XSL experiments by the items they test (theory-neutral MMD)\n"
                 f"2-D variance {stats['variance_2d']:.0%}, stress {stats['stress']:.2f}", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=7.5, frameon=False, loc="best")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{out_base}.{ext}", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main.
# ---------------------------------------------------------------------------


def corpus_group(label: str) -> str:
    fam = experiment_family(label)
    return fam if fam != label else "other corpus"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RESULTS / "design_space")
    ap.add_argument("--predictions", type=Path, default=RESULTS / "compare_theories/predictions.npz",
                    help="compare_theories output, for the disagreement profiles")
    ap.add_argument("--n-random", type=int, default=10, help="matched random designs per experiment")
    ap.add_argument("--n-ref", type=int, default=20, help="random designs pooled as the reference")
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    s = args.sigma

    corpus = load_corpus(subjects=False)
    designs = load_designs()
    exps = [(c.label, "corpus", corpus_group(c.label), np.nan, [c]) for c in corpus]
    exps += [(d["id"], "design", d["pair"], i, [a.condition for a in d["arms"]])
             for i, d in enumerate(designs)]
    print(f"{len(exps)} experiments ({len(corpus)} corpus conditions, {len(designs)} designs)")

    def feats(conds: list[Condition]) -> np.ndarray:
        return np.vstack([item_features(c) for c in conds])

    def rand_feats(conds: list[Condition]) -> np.ndarray:
        return feats([random_like(c, rng) for c in conds])

    rows, blocks, item_rows = [], [], []
    for eid, kind, group, order, conds in exps:
        X = feats(conds)
        R = np.vstack([rand_feats(conds) for _ in range(args.n_ref)])
        vals = {"diversity": diversity(X, s), "repr": representativeness(X, R, s), "mmd_ref": mmd(X, R, s)}
        rand = []
        for _ in range(args.n_random + 1):
            Z = rand_feats(conds)
            rand.append({"diversity": diversity(Z, s), "repr": representativeness(Z, R, s),
                         "mmd_ref": mmd(Z, R, s)})
        base = {k: np.mean([r[k] for r in rand[1:]]) for k in vals}
        c0 = conds[0]
        meta = {"exp_id": eid, "kind": kind, "order": order, "n_items": len(X),
                "n_words": len(c0.words), "n_objects": len(c0.objects), "n_trials": c0.n_trials,
                "words_per_trial": float(np.mean([len(w) for w in c0.train_words])),
                "objects_per_trial": float(np.mean([len(o) for o in c0.train_objects])),
                **{f"mean_{f}": float(v) for f, v in zip(FEATURES, X.mean(0))}}
        for src, grp, v in ((kind, group, vals), ("random", RANDOM, rand[0])):
            rows.append({**meta, "source": src, "group": grp, **v,
                         **{f"{k}_rel": v[k] - base[k] for k in vals}})
        blocks.append(X)
        item_rows += [{"exp_id": eid, "group": group, **dict(zip(FEATURES, x))} for x in X]
    df = pd.DataFrame(rows)
    df["div_rank"] = percentile_rank(df.diversity_rel.to_numpy())
    df["repr_rank"] = percentile_rank(df.repr_rel.to_numpy())
    df.to_csv(out / "experiments.csv", index=False)
    pd.DataFrame(item_rows).to_csv(out / "items.csv", index=False)
    cols = ["div_rank", "repr_rank", "diversity_rel", "repr_rel", "mmd_ref_rel"]
    groups = pd.concat([group_means(df.assign(group=df.source.map(
        {"corpus": "all corpus", "design": "all designs", "random": RANDOM})), cols),
        group_means(df[df.source != "random"], cols)], ignore_index=True)
    groups.to_csv(out / "groups.csv", index=False)

    real = df[df.source != "random"].reset_index(drop=True)
    ids = list(real.exp_id)
    D = mmd_matrix(blocks, s)
    pd.DataFrame(D, ids, ids).to_csv(out / "distances.csv")
    Y, share = classical_mds(D)
    stats = {"space": "neutral", "n": len(ids), "variance_2d": share, "stress": kruskal_stress(D, Y)}
    coords = pd.DataFrame({"exp_id": ids, "kind": real.kind, "group": real.group, "x": Y[:, 0], "y": Y[:, 1]})
    coords.to_csv(out / "coords.csv", index=False)
    pd.DataFrame([stats]).to_csv(out / "mds.csv", index=False)

    grp = real.group.to_numpy()
    order = real.order.to_numpy(float)
    explo = [exploration(D, grp, order, "neutral")]
    mant = []
    if args.predictions.exists():
        z = np.load(args.predictions, allow_pickle=True)
        sizes = [c.n_items for c in corpus] + [sum(a.condition.n_items for a in d["arms"]) for d in designs]
        if list(z["conditions"]) + list(z["designs"]) != ids:
            raise SystemExit("predictions.npz experiments do not match the corpus and queue")
        full = np.hstack([z["fit"], z["design"]])
        ok = ~np.isnan(full).any(1)
        per_theory = [np.split(full[t], np.cumsum(sizes)[:-1]) for t in np.flatnonzero(ok)]
        P = euclidean_distances(experiment_profiles(per_theory))
        explo.append(exploration(P, grp, order, "profile"))
        corp = np.flatnonzero(real.kind == "corpus")
        for name, idx in (("all", np.arange(len(ids))), ("corpus", corp)):
            r, p = mantel(D[np.ix_(idx, idx)], P[np.ix_(idx, idx)], seed=args.seed)
            mant.append({"experiments": name, "n": len(idx), "n_theories": int(ok.sum()),
                         "spearman_r": r, "p": p})
        pd.DataFrame(mant).to_csv(out / "mantel.csv", index=False)
    else:
        print(f"no {args.predictions}: skipping the profile space and Mantel test")
    explo = pd.concat(explo, ignore_index=True)
    explo.to_csv(out / "exploration.csv", index=False)

    if not args.no_plots:
        plot_fig4(groups[groups.group.isin(set(df.group) | {"all corpus", "all designs"})],
                  out / "design_space_fig4")
        plot_map(coords, stats, out / "design_space_map")

    pd.set_option("display.width", 200)
    print("\nMean percentile rank per group (relative to matched random designs):")
    print(groups.round(3).to_string(index=False))
    print("\nExploration:")
    print(explo.round(3).to_string(index=False))
    print(f"\nMDS: 2-D variance {share:.2f}, stress {stats['stress']:.3f}")
    if mant:
        print("\nMantel (neutral MMD vs disagreement profile):")
        print(pd.DataFrame(mant).round(3).to_string(index=False))
    print(f"\nwrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

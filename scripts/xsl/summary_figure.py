"""Summary figure of the XSL model fits (docs/figures/xsl_summary_figure.{png,svg,pdf}).

A  Held-out NLL relative to kachergis under the strictest score: cold-started
   5-fold CV with whole experiments held out (results/xsl/compare_theories,
   lean xsl_09 from results/xsl/lesion_xsl_09).
B  Predicted vs human mean accuracy per condition, full-corpus fits
   (population-mean predictions under the random-ability fit).
C  Late-repetition gain (9 minus 3 late exposures) in the filtering
   experiment at each number of early exposures.

    .venv/bin/python scripts/xsl/summary_figure.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.xsl.corpus import load_corpus  # noqa: E402

OUT = ROOT / "docs/figures"
GEN, INC = "#257de0", "#f47230"          # categorical slots 1-2 (validated)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

NAMES = {"kachergis": "kachergis", "inc_fazly": "fazly", "inc_uncfam_gamma": "uncfam_gamma",
         "inc_uncfam_attention": "uncfam_attention", "inc_tilles": "tilles",
         "inc_bayesian_decay": "Bayesian_decay"}


def load_scores() -> list[tuple[str, str, int, float]]:
    rows = []
    for r in csv.DictReader(open(ROOT / "results/xsl/compare_theories/theories.csv")):
        if r["group"] == "baseline" or not r["heldout_nll_cold_grouped"]:
            continue
        rows.append((NAMES.get(r["label"], r["label"]), r["group"], int(r["n_free_fit"]),
                     float(r["heldout_nll_cold_grouped"])))
    lesion = json.loads((ROOT / "results/xsl/lesion_xsl_09/cv.json").read_text())
    lean = lesion["lean"]
    rows.append(("xsl_09, lesioned (lean)", "generated", 11, float(lean["heldout_nll"])))
    return rows


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=8, width=0.8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def panel_a(ax, rows) -> None:
    ref = next(v for n, _, _, v in rows if n == "kachergis")
    rows = sorted(rows, key=lambda r: r[3], reverse=True)
    y = np.arange(len(rows))
    for i, (name, group, k, v) in enumerate(rows):
        c = GEN if group == "generated" else INC
        ax.plot([0, v - ref], [i, i], color=c, linewidth=2, solid_capstyle="round")
        ax.scatter([v - ref], [i], s=28, color=c, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(v - ref + (-8 if v < ref else 8), i, f"k={k}", va="center",
                ha="right" if v < ref else "left", fontsize=6.5, color=INK2)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.5)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_xlabel("held-out NLL minus kachergis  (\u2190 better | worse \u2192)\ncold start, whole experiments held out", fontsize=8, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-330, 590)


def condition_means():
    z = np.load(ROOT / "results/xsl/compare_theories/predictions.npz", allow_pickle=True)
    corpus = load_corpus(subjects=False)
    sizes = [c.n_items for c in corpus]
    cuts = np.cumsum(sizes)[:-1]
    labels = [str(x) for x in z["labels"]]
    human = np.array([b.mean() for b in np.split(z["human"], cuts)])
    pred = {lab: np.array([b.mean() for b in np.split(z["fit"][i], cuts)]) for i, lab in enumerate(labels)}
    n = np.array([c.n_subj for c in corpus], dtype=float)
    return [c.label for c in corpus], human, pred, n


def panel_b(axes, conds, human, pred, n) -> None:
    filt = np.array([c.startswith("filt") for c in conds])
    for ax, (lab, title, color) in zip(axes, [("xsl_14", "xsl_14 (generated)", GEN),
                                              ("kachergis", "kachergis", INC),
                                              ("inc_fazly", "fazly", INC)]):
        p = pred[lab]
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
        ax.scatter(human[~filt], p[~filt], s=14, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter(human[filt], p[filt], s=14, facecolor="white", edgecolor=color, linewidth=1.0, zorder=3)
        rms = np.sqrt(np.average((p - human) ** 2, weights=n))
        r = np.corrcoef(p, human)[0, 1]
        ax.text(0.04, 0.96, f"{title}\nr = {r:.2f}, RMS = {rms:.3f}", transform=ax.transAxes,
                fontsize=7.5, color=INK, va="top")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("human accuracy", fontsize=8, color=INK)
    axes[0].set_ylabel("predicted accuracy", fontsize=8, color=INK)
    axes[2].scatter([], [], s=14, facecolor="white", edgecolor=INK2, label="filtering conditions")
    axes[2].scatter([], [], s=14, color=INK2, label="other conditions")
    axes[2].legend(fontsize=6.5, frameon=False, loc="lower right", handletextpad=0.2)


def panel_c(ax, conds, human, pred) -> None:
    idx = {c: i for i, c in enumerate(conds)}
    early = [0, 3, 6, 9]

    def gain(v):
        return [v[idx[f"filt{e}E_9L"]] - v[idx[f"filt{e}E_3L"]] for e in early]

    series = [("people", gain(human), INK, "-", "o"),
              ("xsl_14", gain(pred["xsl_14"]), GEN, "-", "o"),
              ("kachergis", gain(pred["kachergis"]), INC, "-", "s"),
              ("fazly", gain(pred["inc_fazly"]), INC, (0, (4, 2)), "D")]
    for name, g, color, ls, m in series:
        ax.plot(early, g, color=color, linewidth=2, linestyle=ls, marker=m, markersize=5,
                markeredgecolor="white", markeredgewidth=1.0)
        ax.text(9.4, g[-1], name, fontsize=7.5, color=INK, va="center")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(early)
    ax.set_xlim(-0.5, 14)
    ax.set_xlabel("early exposures per word", fontsize=8, color=INK)
    ax.set_ylabel("gain from 3 to 9 late exposures", fontsize=8, color=INK)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig = plt.figure(figsize=(7.2, 6.2), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.38, wspace=0.38,
                          left=0.19, right=0.98, top=0.95, bottom=0.08)
    a = fig.add_subplot(gs[0, :2])
    c = fig.add_subplot(gs[0, 2])
    bs = [fig.add_subplot(gs[1, i]) for i in range(3)]
    for ax in [a, c, *bs]:
        style(ax)
    panel_a(a, load_scores())
    conds, human, pred, n = condition_means()
    panel_b(bs, conds, human, pred, n)
    panel_c(c, conds, human, pred)
    for ax, letter, x in [(a, "a", -0.32), (c, "b", -0.32), (bs[0], "c", -0.36)]:
        ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", color=INK)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"xsl_summary_figure.{ext}", dpi=300)
    print(f"wrote {OUT}/xsl_summary_figure.(png|svg|pdf)")


if __name__ == "__main__":
    main()

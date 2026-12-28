"""Phase 1 of the Eleusis pilot: can one session recover a learner's biases?

Simulated learners with known biases answer the pilot's items. Each session
is then fitted by three models: two that use rules (`average`, `commit`) and
a rival that uses none (`similarity`). The model with the best score on
held-out sequences wins.

Learners that follow the fitted model
  average, commit   see src/eleusis/learners.py
Learners that do not
  three rules       draws three rules per sequence and averages them
  extra rules       also considers rules missing from the language, such as
                    "multiple of 3" or "red or even"
  inattentive       guesses on a random 30% of sequences
  similarity        uses no rules; accepts cards resembling the accepted ones

`recovery.csv`   correlation, mean error and 90% interval coverage per bias
`fits.csv`       how often each model wins, and beats the learner's base rate
`power.csv`      chance that 20 vs 20 sessions detect a difference in one bias
                 (Welch t-test, p < .05) when sessions within a group vary
                 with an SD of 15% of the bias's range

Usage (from the repo root):
    .venv/bin/python scripts/eleusis/recovery.py --out OUT
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eleusis.items import ITEMS_PATH, load  # noqa: E402
from src.eleusis.learners import (BIASES, RANGES, Evidence, Grid, RuleModel, SimilarityModel,  # noqa: E402
                                  answer, base_rate_held_out, held_out, posterior)
from src.eleusis.rules import N_CARDS, RANK, RED, RuleLanguage, Simple, _simple_rules  # noqa: E402

MATCHED = ("average", "commit")
MISMATCHED = ("three rules", "extra rules", "inattentive", "similarity")
ERROR = 0.05
CHUNKS = 6
LO, HI = np.array([RANGES[b] for b in BIASES]).T


def wide_language() -> RuleLanguage:
    """The language plus static rules the fitted model does not know."""
    extra = {"multiple of 3": RANK % 3 == 0, "not a multiple of 3": RANK % 3 != 0,
             "red or even": RED | (RANK % 2 == 0), "black or even": ~RED | (RANK % 2 == 0),
             "red or odd": RED | (RANK % 2 == 1), "black or odd": ~RED | (RANK % 2 == 1),
             "4 to 10": (RANK >= 4) & (RANK <= 10), "3 or below, or above 10": (RANK <= 3) | (RANK > 10)}
    return RuleLanguage(_simple_rules() + [
        Simple(n, "extra", "suit" if "red" in n or "black" in n else "rank", False,
               np.tile(v, (N_CARDS, 1))) for n, v in extra.items()])


class Simulator:
    def __init__(self, items):
        self.items = items
        self.ev = [Evidence.of(i) for i in items]
        self.wide = wide_language()
        self.wide_ev = [Evidence.of(i, self.wide) for i in items]
        self.similar = SimilarityModel(items)

    def session(self, kind: str, biases: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
        if kind == "similarity":
            g = rng.integers(len(self.similar.points))
            return [(rng.random(p.shape[1]) < p[g]).astype(int) for p in self.similar.p]
        if kind == "extra rules":
            out = []
            for ev in self.wide_ev:
                vote = ev.votes[rng.choice(len(ev.fits), p=posterior(ev, biases, self.wide))]
                out.append((rng.random(len(vote)) < ERROR + (1 - 2 * ERROR) * vote).astype(int))
            return out
        mode = kind if kind in MATCHED else "commit" if kind == "inattentive" else "average"
        out = [answer(ev, biases, mode, ERROR, rng, 3 if kind == "three rules" else None)
               for ev in self.ev]
        if kind == "inattentive":
            out = [rng.integers(0, 2, len(y)) if rng.random() < 0.3 else y for y in out]
        return out


def run_learners(kind: str, chunk: int, n: int, seed: int, items) -> pd.DataFrame:
    rng = np.random.default_rng([seed, (MATCHED + MISMATCHED).index(kind), chunk])
    sim = Simulator(items)
    rules = {m: RuleModel(items, m) for m in MATCHED}
    no_suit = Grid()
    no_suit.axes["suit"] = (0.0,)
    fixed = {m: RuleModel(items, m, no_suit) for m in MATCHED} if kind in MATCHED else {}
    rows = []
    for _ in range(n):
        b = rng.uniform(LO, HI)
        y = sim.session(kind, b, rng)
        ll = {m: r.loglik(y) for m, r in rules.items()}
        score = {m: held_out(v) for m, v in ll.items()}
        score["similarity"] = held_out(sim.similar.loglik(y))
        mode = max(MATCHED, key=score.get)
        est = rules[mode].estimate(ll[mode].sum(0))
        row = {"kind": kind, "winner": max(score, key=score.get), "rule_mode": mode,
               "base_rate": base_rate_held_out(y), "accept_rate": np.concatenate(y).mean(),
               **{f"score_{m}": s for m, s in score.items()}}
        for j, bias in enumerate(BIASES):
            row[f"true_{bias}"] = b[j]
            row[f"est_{bias}"], row[f"lo_{bias}"], row[f"hi_{bias}"] = est[bias]
        if fixed:
            est = fixed[mode].estimate(fixed[mode].loglik(y).sum(0))
            row.update({f"nosuit_{bias}": est[bias][0] for bias in BIASES})
        rows.append(row)
    return pd.DataFrame(rows)


def recovery_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind, g in df.groupby("kind", sort=False):
        if kind == "similarity":
            continue  # has no biases to recover
        for b in BIASES:
            t, e = g[f"true_{b}"], g[f"est_{b}"]
            row = {"kind": kind, "bias": b, "r": np.corrcoef(t, e)[0, 1], "mean_error": (e - t).mean(),
                   "coverage_90": ((g[f"lo_{b}"] <= t + 1e-9) & (t <= g[f"hi_{b}"] + 1e-9)).mean()}
            if kind in MATCHED and b != "suit":
                row["r_if_suit_ignored"] = np.corrcoef(t, g[f"nosuit_{b}"])[0, 1]
            rows.append(row)
    return pd.DataFrame(rows)


def fit_table(df: pd.DataFrame) -> pd.DataFrame:
    def one(g):
        rule = g[["score_average", "score_commit"]].max(axis=1)
        wins = {f"wins_{m}": (g.winner == m).mean() for m in MATCHED + ("similarity",)}
        return pd.Series({**wins, "rules_beat_base_rate": (rule > g.base_rate).mean(),
                          "gain_over_base_rate": (rule - g.base_rate).mean(),
                          "rules_beat_similarity": (rule > g.score_similarity).mean()})
    return df.groupby("kind", sort=False)[list(df.columns)].apply(one).reset_index()


def power(bias: str, n_sessions: int, n_group: int, seed: int, items) -> list[dict]:
    """Learners sit mid-range except for `bias`, which differs by `gap`."""
    j, sim = BIASES.index(bias), Simulator(items)
    rng, model = np.random.default_rng([seed, 99, j]), RuleModel(items, "commit")
    span = HI - LO

    def estimates(shift):
        out = []
        for _ in range(n_sessions):
            b = (LO + HI) / 2 + rng.normal(0, 0.15, len(BIASES)) * span
            b[j] += shift * span[j]
            y = sim.session("commit", np.clip(b, LO, HI), rng)
            out.append(model.estimate(model.loglik(y).sum(0))[bias][0])
        return np.array(out)

    rows = []
    for gap in (0.0, 0.1, 0.2, 0.3):
        lo, hi = estimates(-gap / 2), estimates(gap / 2)
        p = [ttest_ind(rng.choice(lo, n_group), rng.choice(hi, n_group), equal_var=False).pvalue
             for _ in range(2000)]
        rows.append({"bias": bias, "gap_share_of_range": gap, "detected": np.mean(np.array(p) < 0.05)})
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--items", type=Path, default=ITEMS_PATH)
    p.add_argument("--n", type=int, default=600, help="simulated learners of each kind")
    p.add_argument("--n-power", type=int, default=400, help="sessions simulated per group and gap")
    p.add_argument("--n-group", type=int, default=20)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    items, _ = load(a.items)
    kinds = MATCHED + MISMATCHED
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [(k, c, len(part)) for k in kinds
                for c, part in enumerate(np.array_split(range(a.n), CHUNKS)) if len(part)]
        learners = ex.map(run_learners, *zip(*jobs), repeat(a.seed), repeat(items))
        powers = ex.map(power, BIASES, repeat(a.n_power), repeat(a.n_group), repeat(a.seed), repeat(items))
        df = pd.concat(learners, ignore_index=True)
        pw = pd.DataFrame([r for rows in powers for r in rows])
    tables = {"learners": df, "recovery": recovery_table(df), "fits": fit_table(df), "power": pw}
    for name, t in tables.items():
        t.to_csv(a.out / f"{name}.csv", index=False)
    for name in ("recovery", "fits"):
        print(f"\n{name}\n{tables[name].round(2).to_string(index=False)}")
    print("\npower\n" + pw.pivot(index="bias", columns="gap_share_of_range", values="detected")
          .loc[list(BIASES)].round(2).to_string())
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Phase 2 of the Eleusis pilot: fit the sessions and apply the go/no-go test.

Reads the finished sessions under a run_llms.py output folder and writes

`sessions.csv`  per session: attention checks, model scores, estimated biases
`groups.csv`    per LLM and stimulus version: the go/no-go measures
`rules.csv`     every stated rule beside the answers given, for coding by hand

Go/no-go measures (the thresholds are proposals)
  checks        share of attention-check probes answered correctly; >= 0.9
  reliability   do two halves of the sessions accept the same probes?
                Correlation over the 96 probes, averaged over random halves and
                stepped up to the full number of sessions; >= 0.8
  gains         held-out log score of the rule model minus each rival, in nats
                per sequence, averaged over sessions; 95% interval above 0. The
                rivals are the similarity model and the overall accept rate.
                The rule model is `average` or `commit`, whichever fits the
                group better.
A group needs at least 4 sessions to be judged.

Sessions run on different item versions can be analysed together as long as
the 12 test sequences are the same; items_v1 and items_v2 differ only in the
"red" attention check. Each session is scored on the checks it saw, and the
`items` column names its version. The old check is easier to fail with careful
rules, so compare `checks` between groups with that column in view.

Usage (from the repo root):
    .venv/bin/python scripts/eleusis/analyse_llms.py --runs OUT --out TABLES

Every src/eleusis/items_v*.json is known; name any other file with --items.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import t as student

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eleusis.items import ITEMS_PATH, load  # noqa: E402
from src.eleusis.learners import (BIASES, MODES, Evidence, RuleModel, SimilarityModel,  # noqa: E402
                                  base_rate_held_out, held_out)
from src.eleusis.rules import language  # noqa: E402

GROUP = ["llm", "version", "probes"]
MIN_CHECKS, MIN_RELIABILITY, MIN_SESSIONS = 0.9, 0.8, 4


class Items(NamedTuple):
    name: str
    tests: list
    checks: list


def read_items(paths: list[Path]) -> dict[str, Items]:
    """Item files by the id that sessions store."""
    return {hashlib.sha256(p.read_bytes()).hexdigest()[:12]: Items(p.stem, *load(p)) for p in paths}


def read_runs(runs: Path, known: dict[str, Items]) -> tuple[list[dict], int]:
    """Finished sessions, and how many files are unfinished."""
    records = [json.loads(p.read_text()) for p in sorted(runs.glob("*/*/session_*.json"))]
    used = {r["items"] for r in records}
    if other := used - set(known):
        raise ValueError(f"sessions used an unknown item file ({', '.join(sorted(other))}); pass it with --items")
    tests = [known[i].tests for i in used]
    if any(t != tests[0] for t in tests):
        raise ValueError("sessions used item files with different test items; analyse them separately")
    finished = [r for r in records if r["complete"]]
    return finished, len(records) - len(finished)


def answers_for(record: dict, items) -> list[np.ndarray]:
    by_label = {s["label"]: s["answers"] for s in record["sequences"]}
    return [np.array(by_label[it.label]) for it in items]


def check_accuracy(record: dict, checks) -> float:
    right = []
    for it, y in zip(checks, answers_for(record, checks)):
        right.extend(Evidence.of(it).votes[0] == y)  # exactly one rule fits a check
    return float(np.mean(right))


def reliability(Y: np.ndarray, n_splits: int = 200, seed: int = 0) -> float:
    """Split-half reliability of probe accept rates; `Y` is (sessions, probes)."""
    rng, n, rs = np.random.default_rng(seed), len(Y), []
    if n < 2:
        return float("nan")
    for _ in range(n_splits):
        order = rng.permutation(n)
        a, b = Y[order[:n // 2]].mean(0), Y[order[n // 2:]].mean(0)
        if a.std() and b.std():
            rs.append(np.corrcoef(a, b)[0, 1])
    r = np.mean(rs) if rs else float("nan")
    return float(2 * r / (1 + r))


def interval(x: np.ndarray) -> tuple[float, float, float]:
    m, n = float(np.mean(x)), len(x)
    half = student.ppf(0.975, n - 1) * np.std(x, ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return m, m - half, m + half


def session_table(records: list[dict], known: dict[str, Items]) -> pd.DataFrame:
    tests = known[records[0]["items"]].tests  # shared by all sessions
    rules, similar = {m: RuleModel(tests, m) for m in MODES}, SimilarityModel(tests)
    rows = []
    for r in records:
        y = answers_for(r, tests)
        ll = {m: model.loglik(y) for m, model in rules.items()}
        items = known[r["items"]]
        row = {**{k: r[k] for k in GROUP + ["session"]}, "items": items.name}
        row |= {"checks": check_accuracy(r, items.checks), "accept_rate": np.concatenate(y).mean(),
                "redrawn_replies": sum(len(t["failed"]) for s in r["sequences"] for t in s["turns"]),
                **{f"score_{m}": held_out(v) for m, v in ll.items()},
                "score_similarity": held_out(similar.loglik(y)), "score_base_rate": base_rate_held_out(y)}
        for m, model in rules.items():
            for b, (mean, lo, hi) in model.estimate(ll[m].sum(0)).items():
                row |= {f"{m}_{b}": mean, f"{m}_{b}_lo": lo, f"{m}_{b}_hi": hi}
        rows.append(row)
    return pd.DataFrame(rows)


def group_table(sessions: pd.DataFrame, records: list[dict], tests) -> pd.DataFrame:
    rows = []
    for key, g in sessions.groupby(GROUP, sort=False):
        Y = np.array([np.concatenate(answers_for(r, tests)) for r in records
                      if tuple(r[k] for k in GROUP) == key])
        mode = max(MODES, key=lambda m: g[f"score_{m}"].mean())
        row = {**dict(zip(GROUP, key)), "sessions": len(g),
               "items": " + ".join(sorted(set(g["items"]))), "checks": g.checks.mean(),
               "reliability": reliability(Y), "accept_rate": g.accept_rate.mean(), "rule_model": mode}
        for rival in ("similarity", "base_rate"):
            gain = interval((g[f"score_{mode}"] - g[f"score_{rival}"]).to_numpy())
            row |= dict(zip((f"gain_over_{rival}", f"gain_over_{rival}_lo", f"gain_over_{rival}_hi"), gain))
        for b in BIASES:
            row |= {b: g[f"{mode}_{b}"].mean(), f"{b}_sd": g[f"{mode}_{b}"].std()}
        passed = (row["checks"] >= MIN_CHECKS and row["reliability"] >= MIN_RELIABILITY
                  and row["gain_over_similarity_lo"] > 0 and row["gain_over_base_rate_lo"] > 0)
        row["go"] = "too few sessions" if len(g) < MIN_SESSIONS else "yes" if passed else "no"
        rows.append(row)
    return pd.DataFrame(rows)


def rule_table(records: list[dict], known: dict[str, Items]) -> pd.DataFrame:
    """Stated rules beside the simple rules that give the same eight answers."""
    lang = language()
    ev = {i: {it.label: Evidence.of(it) for it in known[i].tests + known[i].checks}
          for i in {r["items"] for r in records}}
    rows = []
    for r in records:
        for s in r["sequences"]:
            e = ev[r["items"]][s["label"]]
            same = e.fits[(e.votes == np.array(s["answers"])).all(1)]
            simple = [lang.names[h] for h in same if lang.simple[h]]
            rows.append({**{k: r[k] for k in GROUP + ["session"]}, "sequence": s["label"],
                         "stated_rule": s["rule"], "answers": "".join(map(str, s["answers"])),
                         "simple_rules_with_same_answers": "; ".join(simple),
                         "two_part_rules_with_same_answers": len(same) - len(simple)})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True, help="the --out folder of run_llms.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--items", type=Path, nargs="+", default=sorted(ITEMS_PATH.parent.glob("items_v*.json")),
                   help="item files the sessions may have used (default: every shipped version)")
    a = p.parse_args(argv)
    known = read_items(a.items)
    records, unfinished = read_runs(a.runs, known)
    print(f"{len(records)} finished sessions, {unfinished} unfinished (left out)")
    if not records:
        return 1
    sessions = session_table(records, known)
    groups = group_table(sessions, records, known[records[0]["items"]].tests)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, t in (("sessions", sessions), ("groups", groups), ("rules", rule_table(records, known))):
        t.to_csv(a.out / f"{name}.csv", index=False)
    show = GROUP + ["sessions", "items", "checks", "reliability", "rule_model", "gain_over_similarity",
                    "gain_over_base_rate", *BIASES, "go"]
    print(groups[show].round(2).to_string(index=False))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

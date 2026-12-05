"""Lesion study of `xsl_09`: which of its parameters and mechanisms earn their place?

`xsl_09` (commitment-gated claim exclusion with redistributed credit) is the
last step of the generated lineage with a clear held-out gain under cold
grouped CV (−38 NLL on `xsl_08`, 41 ahead of `xsl_03` with 8 more parameters).
Its fold fits leave several parameters at their bounds or unidentified
(`xi` = 1 and `lam` ≈ 6 on every fold; `p`, `Mmax` and `kc` move widely
between refits of the same data). Each variant below pins parameters of
`xsl_09` to fixed values in its own declared parameter block, so the learner
code is unchanged:

  pin             xi = 1, lam = 6 (both at their bound on nearly every fold)
  lean            pin, plus Mmax = 1e9 (no saturation) and p = 0 (decay not
                  scaled by object count): the unidentified parameters removed
  lean-boost      lean, kc = 0: committed pairs get no extra strengthening
  lean-excl       lean, xi = 0: committed objects are not withdrawn from other
                  words (no claim exclusion, so no redistribution)
  lean-commit     lean, kc = 0 and xi = 0 (th is then unused, pinned at .5):
                  no commitment at all
  lean-contig     lean, r = 0 and rho = 0: no recent co-occurrence trace
  lean-testcomp   lean, b = 0: no test-time competition for objects
  lean-boost-freelam, lean-commit-freelam
                  the boost and commitment lesions with lam free again:
                  lam = 6 is pinned because it sits at its bound when
                  commitment is on, but xsl_08 (no commitment) fits it near 1
  core            lean, xi = 0 and b = 0: the two lesions that cost nothing,
                  removed together (interference, contiguity and the
                  commitment boost are left)

Every variant is scored as the generated theories were in
`results/xsl/cv_checks_robust`: cold-started fits on the 5 folds grouped by
experiment family (`cv_folds(47, 5, seed=0, groups=...)`), popsize 12,
maxiter 60, 2 restarts. `xsl_09`, `xsl_10` (the same theory, refit),
`xsl_08` (its parent, which has no commitment) and `xsl_03` are read from
there for comparison.

    .venv/bin/python scripts/xsl/lesion.py run --workers 12
    .venv/bin/python scripts/xsl/lesion.py report

A replicate on other folds and optimiser seeds refits the reference theories
itself (`--fit_refs`), since `cv_checks_robust` only has seed 0:

    .venv/bin/python scripts/xsl/lesion.py run --out results/xsl/lesion_xsl_09_seed1 \
        --seed 1 --fit_seed 1000 --variants lean lean-excl \
        --fit_refs xsl_09 xsl_12 xsl_03 inc_uncfam_gamma --workers 12
    .venv/bin/python scripts/xsl/lesion.py report --out results/xsl/lesion_xsl_09_seed1 \
        --seed 1 --fit_seed 1000 --refs xsl_09 xsl_12 xsl_03 inc_uncfam_gamma

Grouped folds are filled largest family first, so on every fold seed the
filtering family is fold 0, freq369 is in fold 1 and temporal contiguity in
fold 2; the seed only moves the single-condition experiments. Changing the
optimiser seed as well makes those family folds refit replicates.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.xsl.cv_checks import assemble, load_jobs, run_job  # noqa: E402
from src.xsl.corpus import load_corpus  # noqa: E402
from src.xsl.fitting import FitBudget, experiment_family  # noqa: E402
from src.xsl.theory import XSLTheory  # noqa: E402

RESULTS = ROOT / "results" / "xsl"
SOURCE = RESULTS / "debate_xsl_12_vs_inc_fazly_gated" / "leaderboard.json"
REFERENCE = RESULTS / "cv_checks_robust" / "cv.json"
OUT = RESULTS / "lesion_xsl_09"
PARENT = "xsl_09"
SPLIT = "grouped"
OBJECTIVE = "subject"
REFS = (PARENT, "xsl_10", "xsl_08", "xsl_03")  # xsl_08: the parent, without commitment

PIN = {"xi": 1.0, "lam": 6.0}
LEAN = {**PIN, "Mmax": 1e9, "p": 0.0}
_FREE_LAM = {k: v for k, v in LEAN.items() if k != "lam"}
VARIANTS: dict[str, tuple[dict[str, float], str]] = {
    "pin": (PIN, "xi = 1, lam = 6"),
    "lean": (LEAN, "pin + no saturation (Mmax off), no object-count decay scaling (p = 0)"),
    "lean-boost": ({**LEAN, "kc": 0.0}, "lean, no commitment boost (kc = 0)"),
    "lean-excl": ({**LEAN, "xi": 0.0}, "lean, no claim exclusion or redistribution (xi = 0)"),
    "lean-commit": ({**LEAN, "kc": 0.0, "xi": 0.0, "th": 0.5}, "lean, no commitment (kc = 0, xi = 0)"),
    "lean-contig": ({**LEAN, "r": 0.0, "rho": 0.0}, "lean, no contiguity trace (r = 0)"),
    "lean-testcomp": ({**LEAN, "b": 0.0}, "lean, no test-time competition (b = 0)"),
    "lean-boost-freelam": ({**_FREE_LAM, "kc": 0.0}, "lean-boost with lam free"),
    "lean-commit-freelam": ({**_FREE_LAM, "kc": 0.0, "xi": 0.0, "th": 0.5}, "lean-commit with lam free"),
    "core": ({**LEAN, "xi": 0.0, "b": 0.0}, "lean, no claim exclusion and no test-time competition (xi = 0, b = 0)"),
}


def variant_theory(parent: dict[str, Any], name: str, pins: dict[str, float], what: str) -> dict[str, Any]:
    """`parent` (an XSLTheory dump) with `pins` declared as fixed values."""
    params = dict(parent["parameters"])
    missing = set(pins) - set(params)
    if missing:
        raise KeyError(f"{name}: {sorted(missing)} not declared by {parent['name']!r}")
    params.update({k: float(v) for k, v in pins.items()})
    theory = {**parent, "name": f"{parent['name']} [{name}]", "parameters": params,
              "rationale": f"Lesion of {PARENT}: {what}."}
    XSLTheory(**theory)  # validates
    return theory


def variants(source: Path = SOURCE) -> dict[str, dict[str, Any]]:
    parent = next(e for e in json.loads(source.read_text()) if e["label"] == PARENT)["theory"]
    return {name: variant_theory(parent, name, pins, what) for name, (pins, what) in VARIANTS.items()}


def run(args: argparse.Namespace) -> None:
    theories = variants()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variants.json").write_text(json.dumps(theories, indent=2))
    src = {e["label"]: e["theory"] for e in json.loads(SOURCE.read_text())}
    theories.update({label: src[label] for label in args.fit_refs})  # unpinned, as on the leaderboard
    jobs_dir = args.out / "jobs"
    jobs_dir.mkdir(exist_ok=True)
    budget = FitBudget(popsize=args.popsize, maxiter=args.maxiter, restarts=args.restarts, objective=OBJECTIVE,
                       seed=args.fit_seed)
    names = sorted([*args.variants, *args.fit_refs], key=lambda n: -len(XSLTheory(**theories[n]).free_parameters))
    todo = [(n, f) for n in names for f in range(args.cv_folds)
            if not (jobs_dir / f"{n}_{SPLIT}_{f}.json").exists()]
    print(f"{len(todo)} jobs to run on {args.workers} processes", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, theories[n], SPLIT, f, args.cv_folds, args.seed, budget): (n, f)
                   for n, f in todo}
        for fut in as_completed(futures):
            n, f = futures[fut]
            res = fut.result()
            (jobs_dir / f"{n}_{SPLIT}_{f}.json").write_text(json.dumps({"label": n, **res}, indent=2))
            print(f"[{(time.perf_counter() - t0) / 60:6.1f} min] {n} fold {f}: train NLL {res['train_nll']:.1f}, "
                  f"held-out NLL {res['heldout_nll']:.1f} ({res['seconds'] / 60:.0f} min)", flush=True)


def _fmt(x: float) -> str:
    return f"{x:.3g}" if abs(x) < 1e4 else f"{x:.0e}"


def report(args: argparse.Namespace) -> None:
    conditions = load_corpus()
    theories = variants()
    ref = json.loads(REFERENCE.read_text()) if (args.seed, args.fit_seed) == (0, 0) else {}
    src = {e["label"]: e["theory"] for e in json.loads(SOURCE.read_text())}
    rows: dict[str, dict[str, Any]] = {}
    for label in args.refs:
        jobs = load_jobs(args.out, label, SPLIT, args.cv_folds)
        if jobs is not None:
            rows[label] = {**assemble(jobs, conditions), "what": "reference, refit here"}
        elif label in ref:
            rows[label] = {**ref[label][SPLIT], "what": "reference (cv_checks_robust)"}
        else:
            raise FileNotFoundError(f"no {SPLIT} folds for reference {label} at seed {args.seed}/{args.fit_seed}")
        rows[label]["theory"] = src[label]
    for name, (pins, what) in VARIANTS.items():
        jobs = load_jobs(args.out, name, SPLIT, args.cv_folds)
        if jobs is not None:
            rows[name] = {**assemble(jobs, conditions), "what": what, "theory": theories[name]}
    for r in rows.values():
        r["k"] = len(XSLTheory(**r["theory"]).free_parameters) + 2  # + lapse, ability_sd
    out = {k: {kk: vv for kk, vv in v.items() if kk != "theory"} for k, v in rows.items()}
    (args.out / "cv.json").write_text(json.dumps(out, indent=2))

    full, lean = rows[PARENT]["heldout_nll"], rows.get("lean", {}).get("heldout_nll", np.nan)
    base = rows["xsl_03"]["heldout_nll"]
    seeds = (f"Fold seed {args.seed} (`cv_folds(47, 5, seed={args.seed}, groups=...)`), optimiser seed "
             f"{args.fit_seed}. ")
    refs = ("References are refit here on the same folds. " if (args.seed, args.fit_seed) != (0, 0) else
            "References are taken from `../cv_checks_robust`: `xsl_09`, `xsl_10` (the same theory refit: a "
            "direct measure of refit noise), `xsl_08` (its parent, without commitment) and `xsl_03`. ")
    L = ["# Lesion study of `xsl_09`\n",
         "Written by `scripts/xsl/lesion.py`. Cold-started fits on the 5 experiment-grouped folds, popsize 12, "
         "maxiter 60, 2 restarts, the budget of `../cv_checks_robust`. " + seeds + refs + "k counts every "
         "fitted parameter, including lapse and ability_sd.\n",
         "| variant | what | k | held-out NLL | vs xsl_09 | vs lean | vs xsl_03 | per fold (0-4) |",
         "|---|---|---|---|---|---|---|---|"]
    for label, r in rows.items():
        nll = r["heldout_nll"]
        L.append(f"| {label} | {r['what']} | {r['k']} | {nll:.1f} | {nll - full:+.1f} | {nll - lean:+.1f} | "
                 f"{nll - base:+.1f} | " + ", ".join(f"{x:.1f}" for x in r["fold_heldout_nll"]) + " |")

    fams: dict[str, list[int]] = {}
    for i, c in enumerate(conditions):
        fam = experiment_family(c.label)
        fams.setdefault(fam if fam != c.label else "single-condition families", []).append(i)
    labels = list(rows)
    L += ["", "Held-out NLL summed by experiment family:\n",
          "| family | n | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]
    for fam, idx in fams.items():
        L.append(f"| {fam} | {len(idx)} | " + " | ".join(
            f"{sum(rows[lab]['per_condition_nll'][i] for i in idx):.1f}" for lab in labels) + " |")

    L += ["", "Fitted parameters across the 5 folds (min - max; * = at a bound on some fold):\n"]
    for label, r in rows.items():
        th = XSLTheory(**r["theory"])
        cells = []
        for p, (lo, hi) in th.free_parameters.items():
            vals = [fp[p] for fp in r["fold_params"]]
            at = any(min(v - lo, hi - v) <= 1e-6 * (hi - lo) for v in vals)
            cells.append(f"{p} {_fmt(min(vals))}-{_fmt(max(vals))}{'*' if at else ''}")
        sd = [fp["ability_sd"] for fp in r["fold_params"]]
        cells.append(f"ability_sd {min(sd):.2f}-{max(sd):.2f}")
        L.append(f"- **{label}**: " + ", ".join(cells))
    (args.out / "comparison.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("run", "report"))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--popsize", type=int, default=12)
    p.add_argument("--maxiter", type=int, default=60)
    p.add_argument("--restarts", type=int, default=2)
    p.add_argument("--cv_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0, help="fold seed")
    p.add_argument("--fit_seed", type=int, default=0, help="differential-evolution seed (restarts add 1, 2, ...)")
    p.add_argument("--fit_refs", nargs="*", default=[], help="(run) leaderboard theories to refit unpinned")
    p.add_argument("--refs", nargs="+", default=list(REFS), help="(report) reference rows; must include "
                   f"{PARENT} and xsl_03")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args(argv)
    (run if args.command == "run" else report)(args)


if __name__ == "__main__":
    main()

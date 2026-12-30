"""Build the Eleusis pilot's item set and print it for checking by hand.

Usage (from the repo root):
    .venv/bin/python scripts/eleusis/build_items.py --out ITEMS.json

The defaults reproduce src/eleusis/items_v2.json. Version 1 had the same
test items; its "red" attention check also fitted more detailed rules, such as
"red, alternating lower and higher".
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eleusis.items import (attention_check, candidates, choose_set, fitting_simple,  # noqa: E402
                               problems, save, set_problems, _logdet, information)
from src.eleusis.rules import card_name, language  # noqa: E402


def show(item) -> str:
    def cards(cs):
        return " ".join(card_name(c) for c in cs)
    rules = "; ".join(language().names[h] for h in fitting_simple(item))
    return (f"{item.label:<20} [{card_name(item.run[0])}] {cards(item.run[1:]):<22} "
            f"no: {cards(item.rejected) or '-':<4} next: {cards(item.probes):<20} "
            f"new [{card_name(item.new_starter)}]: {cards(item.new_probes):<13} | {rules}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-items", type=int, default=12)
    p.add_argument("--tries", type=int, default=24000, help="random sequences drawn in all")
    p.add_argument("--restarts", type=int, default=24)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    chunks = 24
    with ProcessPoolExecutor(a.workers) as ex:
        seeds = [a.seed * 1000 + i for i in range(chunks)]
        pool = [it for part in ex.map(candidates, seeds, repeat(a.tries // chunks)) for it in part]
        print(f"{len(pool)} usable candidates from {a.tries}", flush=True)
        sets = list(ex.map(choose_set, repeat(pool), repeat(a.n_items), range(a.restarts)))
    clean = [s for s in sets if not set_problems(s)]
    if not clean:
        print("no set meets the constraints:", *(set_problems(s) for s in sets), sep="\n  ")
        return 1
    best = max(clean, key=lambda s: _logdet(sum(information(i) for i in s)))
    test = [replace(it, label=f"item {i + 1}") for i, it in enumerate(best)]
    checks = [attention_check("red", a.seed, crossed=True), attention_check("higher", a.seed)]
    assert not any(problems(i) for i in test) and not any(problems(i, check=True) for i in checks)
    save(a.out, test, checks, {"version": 2, "seed": a.seed, "tries": a.tries,
                               "restarts": a.restarts, "candidates": len(pool)})
    print(*(show(i) for i in test + checks), sep="\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

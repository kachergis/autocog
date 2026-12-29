"""Copy the teams package with AutoCog's sessions filed under the right
experiment.

The package predates the Study 2 correction (upstream PR 3): 33 of its 218
AutoCog sessions, all from cycles 3-5, sit in the other experiment of the
same cycle. This rebuilds AutoCog's `data/` from the published
`analysis/corrected/trials.csv` and links everything else to the original,
which is only read.

    .venv/bin/python scripts/correct_teams_package.py --package PKG \\
        --trials trials.csv --out CORRECTED
Then pass CORRECTED to compare_teams.py or design_space.py as --package.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

AUTOCOG = "AutoCog"


def corrected_package(package: Path, trials: Path, out: Path) -> Path:
    """`out` = the package with AutoCog's data taken from `trials`."""
    package, out = Path(package).resolve(), Path(out)
    out.mkdir(parents=True)          # never write into an existing folder
    for p in package.iterdir():
        if p.is_dir() and p.name != AUTOCOG:
            (out / p.name).symlink_to(p)
    (out / AUTOCOG).mkdir()
    for p in (package / AUTOCOG).iterdir():
        if p.name != "data":
            (out / AUTOCOG / p.name).symlink_to(p)
    rows = defaultdict(list)
    with Path(trials).open(newline="") as f:
        for r in csv.DictReader(f):
            rows[r["experiment"]].append(r)
    for name, rs in rows.items():
        rnd, obs = map(int, re.fullmatch(r"round_(\d+)_obs_(\d+)", name).groups())
        d = out / AUTOCOG / "data" / f"round_{rnd:02d}" / "experiments" / f"exp_{obs:02d}"
        d.mkdir(parents=True)
        with (d / "data.txt").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["participant", "stimulus_0", "stimulus_1", "validities", "choice"])
            w.writerows([r["session"], r["option_a"], r["option_b"], r["validities"], r["choice"]]
                        for r in rs)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--trials", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(corrected_package(a.package, a.trials, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

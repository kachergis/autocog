"""Export frozen Phase 3 designs to runnable jsPsych experiments.

Each design becomes a self-contained folder under experiments/xsl_jspsych/:

    index.html   loads jsPsych 7 from a CDN, the runtime and the design
    xsl.js       copy of experiments/xsl_jspsych/runtime/xsl.js
    design.js    window.XSL_DESIGN: the frozen training sequence and test items
    README.md    the design, its pre-registered decision rule and every
                 theory's frozen prediction

Before writing, the queue record's sha256 is recomputed: a design whose
record has changed since it was frozen is refused.

    .venv/bin/python scripts/xsl/export_jspsych.py            # the three lead designs
    .venv/bin/python scripts/xsl/export_jspsych.py --ids ID ... # any queued designs
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.xsl.design import _sha256  # noqa: E402

OUT = ROOT / "experiments/xsl_jspsych"
RUNTIME = OUT / "runtime/xsl.js"
QUEUES = sorted((ROOT / "results/xsl").glob("designs_*/queue.json"))
LEAD = ("order_matched_counts_novelty_capture", "me_vs_cooccurrence_1word_trios",
        "retroactive_object_reappearance_decay")
JSPSYCH = "https://unpkg.com/jspsych@7.3.4"
PLUGINS = {"html-keyboard-response": "1.1.3", "html-button-response": "1.2.0",
           "instructions": "1.1.4", "preload": "1.1.3"}

INDEX = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Word learning study</title>
  <script src="{jspsych}"></script>
{plugins}
  <link rel="stylesheet" href="{jspsych_css}">
  <style>
    body {{ background: #ffffff; color: #191919; }}
    .xsl-row {{ display: flex; gap: 32px; justify-content: center; align-items: center; min-height: 200px; }}
    .xsl-word {{ font-size: 28px; min-height: 36px; margin: 16px 0; }}
    .xsl-prompt {{ font-size: 20px; }}
    .xsl-choice {{ padding: 6px; margin: 6px; background: #ffffff; }}
    .xsl-choice:hover {{ border-color: #257de0; }}
    .xsl-replay {{ margin-bottom: 16px; }}
    #jspsych-html-button-response-btngroup {{ max-width: 980px; margin: 0 auto; }}
  </style>
</head>
<body>
  <script src="design.js"></script>
  <script src="xsl.js"></script>
  <script>
    // Settings for this run. See README.md: for a real run, supply imageFiles and
    // audioFiles, and a completionUrl (or an onFinish that saves the data).
    const XSL_CONFIG = {{}};
    XSL.run(window.XSL_DESIGN, XSL_CONFIG);
  </script>
</body>
</html>
"""


def find(ids: list[str]) -> list[dict]:
    records = {}
    for q in QUEUES:
        for r in json.loads(q.read_text()):
            records[r["id"]] = r
    out = []
    for want in ids:
        hits = [r for k, r in records.items() if k == want or r["design"]["name"] == want]
        if len(hits) != 1:
            raise SystemExit(f"{want}: {len(hits)} queued designs match")
        out.append(hits[0])
    return out


def check_hash(r: dict) -> None:
    body = {k: v for k, v in r.items() if k not in ("id", "frozen_at", "sha256")}
    if _sha256(body) != r["sha256"]:
        raise SystemExit(f"{r['id']}: queue record no longer matches its frozen sha256")


def readme(r: dict) -> str:
    d, p, pw, rule = r["design"], r["proposal"], r["power"], r["decision_rule"]
    a, b = r["pair"]
    arm = d["arms"][0]
    groups: dict[str, int] = {}
    for t in arm["test"]:
        groups[t["group"]] = groups.get(t["group"], 0) + 1
    lines = [
        f"# {d['name']}",
        "",
        f"Frozen design `{r['id']}` (sha256 `{r['sha256']}`), frozen {r['frozen_at']}, "
        f"built to discriminate **{a}** and **{b}**. Exported by `scripts/xsl/export_jspsych.py`.",
        "",
        "## Design",
        "",
        f"One arm: {arm['n_words']} words, {arm['n_objects']} objects, {arm['n_trials']} training trials "
        f"in a fixed order, then {len(arm['test'])} test items "
        f"({', '.join(f'{n} {g}' for g, n in groups.items())}). "
        f"Planned N = {r['planned_n_per_arm']}.",
        "",
        f"**Rationale (written by the designer; check it against the predictions below).** {p['rationale']}",
        "",
        "## Pre-registered decision rule",
        "",
        "Contrast, computed on per-item mean accuracy across participants:",
        "",
        "```python",
        p["contrast_source"].strip(),
        "```",
        "",
        f"A value above **{rule['threshold']:+.4f}** favours `{rule['favours_above']}`. "
        f"Simulated power at N = {pw['n_subj']}: {pw['power']:.3f} "
        f"(P(correct decision | {a}) {pw['hit_rate'][a]:.3f}, | {b} {pw['hit_rate'][b]:.3f}). "
        "Add a third outcome before running: a value outside every theory's predictive interval "
        "supports neither.",
        "",
        "## Frozen predictions (every theory on the leaderboard)",
        "",
        "| theory | predicted contrast |",
        "|---|---|",
    ]
    preds = sorted(((k, v["contrast"]) for k, v in r["predictions"].items() if "contrast" in v),
                   key=lambda kv: kv[1])
    lines += [f"| {k} | {v:+.4f} |" for k, v in preds]
    lines += [
        "",
        "## Running it",
        "",
        "Serve the folder over HTTP (e.g. `python -m http.server` here, then open `index.html`), or upload it "
        "to JATOS, Pavlovia or Cognition.run. Settings go in `XSL_CONFIG` in `index.html`:",
        "",
        "- `imageFiles`: list of image URLs, at least "
        f"{arm['n_objects']}. Without it the runtime draws coloured shapes, which are easy to name: "
        "**piloting only**. Use novel-object images like those of the corpus experiments.",
        "- `audioFiles`: `{pseudoword: url}`. Without it words are spoken by the browser's speech synthesis, "
        "whose voice differs across browsers: **piloting only**.",
        "- `completionUrl`: e.g. a Prolific completion link. Prolific's `PROLIFIC_PID`, `STUDY_ID` and "
        "`SESSION_ID` URL parameters are recorded with every row.",
        "- `onFinish`: function(jsPsych) to save `jsPsych.data.get()` to a server. `saveLocalCsv` "
        "(default true) downloads a CSV, for piloting.",
        "- `?debug=1` in the URL: 20x faster training, words printed, no CSV download (for checking a build).\n- Timing: `objectOnsetMs` (1000), `wordMs` (1000 per word), `postWordsMs` (500), `itiMs` (500).",
        "",
        "Fixed across participants: the training sequence and its order (the predictions were computed on it). "
        "Randomised per participant: which pseudoword and picture stand for each design label, the order "
        "words are spoken within a trial, object positions, and the test order. None of these change a "
        "theory's prediction.",
        "",
        "Data: one row per trial. Test rows have `word`, `correct_object`, `chosen_object`, `correct` and "
        "`group` (the item type the contrast uses); the last row has the participant's `word_map` and "
        "`object_map`.",
        "",
    ]
    return "\n".join(lines)


def export(r: dict) -> Path:
    check_hash(r)
    folder = OUT / r["id"]
    folder.mkdir(parents=True, exist_ok=True)
    design = {"id": r["id"], "sha256": r["sha256"], "name": r["design"]["name"], "arms": r["design"]["arms"]}
    (folder / "design.js").write_text("window.XSL_DESIGN = " + json.dumps(design, indent=1) + ";\n")
    shutil.copyfile(RUNTIME, folder / "xsl.js")
    plugins = "\n".join(f'  <script src="https://unpkg.com/@jspsych/plugin-{n}@{v}"></script>'
                        for n, v in PLUGINS.items())
    (folder / "index.html").write_text(INDEX.format(jspsych=JSPSYCH, plugins=plugins,
                                                    jspsych_css=f"{JSPSYCH}/css/jspsych.css"))
    (folder / "README.md").write_text(readme(r))
    return folder


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", nargs="+", default=list(LEAD), help="queue ids or design names")
    args = p.parse_args(argv)
    for r in find(args.ids):
        print(f"exported {export(r).relative_to(ROOT)}")


if __name__ == "__main__":
    main()

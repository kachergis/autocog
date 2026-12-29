"""Phase 2 of the Eleusis pilot: LLMs take the task as subjects.

Writes one file per session, OUT/<llm>/<version>_<probes>/session_00.json.
Files are saved after every reply. Run the same command again to resume:
finished sessions are skipped and stopped ones continue. A file is never
continued under other settings, items or prompts.

Start with --dry-run, which prints the plan and one sequence's messages and
calls nothing. Then try one session per LLM (--sessions 1), which reports
tokens per session, before paying for all 200.

Subjects: gemini, opus, gpt, deepseek, glm. They need GEMINI_API_KEY (or
GOOGLE_API_KEY), ANTHROPIC_API_KEY, OPENAI_API_KEY and OPENROUTER_API_KEY, in
the environment or a .env file. `sim-static` and `sim-sequential` are free
simulated learners that read the same messages.

Usage (from the repo root):
    .venv/bin/python scripts/eleusis/run_llms.py --out OUT --dry-run
    .venv/bin/python scripts/eleusis/run_llms.py --out OUT --sessions 1
    .venv/bin/python scripts/eleusis/run_llms.py --out OUT
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eleusis.items import ITEMS_PATH, load  # noqa: E402
from src.eleusis.session import PROBES, VERSIONS, instructions, plan_session, run_session, turns  # noqa: E402
from src.eleusis.subjects import KEYS, LLMS, SIMULATED, make_subject, settings  # noqa: E402


def session_path(out: Path, llm: str, version: str, probes: str, session: int) -> Path:
    return out / llm / f"{version}_{probes}" / f"session_{session:02d}.json"


def missing_keys(llms: list[str]) -> list[str]:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    providers = dict.fromkeys(LLMS[m]["provider"] for m in llms if m in LLMS)
    return [" or ".join(KEYS[p]) for p in providers if not any(os.environ.get(k) for k in KEYS[p])]


def tokens(record: dict) -> Counter:
    """Token counts of all replies, redrawn ones included. Draws that failed
    inside the client are billed but missing, as they return no usage."""
    c: Counter = Counter()
    turns_ = [t for s in record["sequences"] for t in s["turns"]]
    failed = [f for t in [*turns_, record.get("error") or {}] for f in t.get("failed", [])]
    for r in turns_ + failed:
        c.update({k: v for k, v in r.get("usage", {}).items() if "token" in k and isinstance(v, int)})
    return c


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--llms", nargs="+", choices=[*LLMS, *SIMULATED], default=list(LLMS))
    p.add_argument("--versions", nargs="+", choices=VERSIONS, default=list(VERSIONS))
    p.add_argument("--probes", choices=PROBES, default="together",
                   help="one message per sequence, per probe, or a new conversation per probe")
    p.add_argument("--sessions", type=int, default=20, help="per LLM and stimulus version")
    p.add_argument("--items", type=Path, default=ITEMS_PATH)
    p.add_argument("--seed", type=int, default=0, help="sets sequence and probe orders")
    p.add_argument("--workers", type=int, default=4, help="sessions run at once, per LLM")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    tests, checks = load(a.items)
    plan = plan_session(tests, checks, a.seed, 0)
    calls = sum(len(turns(s["item"], s["order"], "cards", a.probes, 1, len(plan))) for s in plan)
    jobs = [(m, v, s) for m in a.llms for s in range(a.sessions) for v in a.versions]
    print(f"{len(jobs)} sessions, {calls} messages each, {len(jobs) * calls} in all "
          f"({', '.join(a.llms)}; {', '.join(a.versions)}; probes {a.probes})")

    if a.dry_run:
        for v in a.versions:
            print(f"\n{'=' * 20} {v}: instructions {'=' * 20}\n{instructions(v, False)}")
            for t in turns(plan[0]["item"], plan[0]["order"], v, a.probes, 1, len(plan)):
                print(f"\n{'-' * 20} message {'-' * 20}\n{t.prompt}")
        return 0
    if need := missing_keys(a.llms):
        print("Missing API keys: " + "; ".join(need), file=sys.stderr)
        return 2

    items_id = hashlib.sha256(a.items.read_bytes()).hexdigest()[:12]

    def one(llm: str, version: str, session: int) -> dict:
        header = {"llm": llm, "settings": settings(llm), "version": version, "probes": a.probes,
                  "session": session, "seed": a.seed, "items": items_id}
        return run_session(make_subject(llm, session), tests, checks, header,
                           session_path(a.out, llm, version, a.probes, session))

    pools = {m: ThreadPoolExecutor(a.workers) for m in a.llms}
    futures = {pools[m].submit(one, m, v, s): (m, v, s) for m, v, s in jobs}
    failed, used, done = 0, {m: Counter() for m in a.llms}, Counter()
    try:
        for i, f in enumerate(as_completed(futures), 1):
            m, v, s = futures[f]
            try:
                used[m].update(tokens(f.result()))
                done[m] += 1
                note = "done"
            except Exception as exc:  # noqa: BLE001 - one session must not stop the rest
                failed += 1
                note = f"FAILED {type(exc).__name__}: {str(exc)[:200]}"
            print(f"[{i}/{len(jobs)}] {m} {v} session {s}: {note}", flush=True)
    except KeyboardInterrupt:
        print("Stopping after the replies in progress. Run again to resume.", file=sys.stderr)
        raise
    finally:
        for pool in pools.values():
            pool.shutdown(cancel_futures=True)
    for m in a.llms:
        if done[m]:
            each = ", ".join(f"{k} {n / done[m]:,.0f}" for k, n in sorted(used[m].items()))
            print(f"{m}: per finished session: {each or 'no usage reported'}")
    print(f"{failed} of {len(jobs)} sessions failed" + ("; run again to resume" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

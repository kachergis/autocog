"""One session of the Eleusis pilot, given to an LLM as a conversation.

A session is 12 test sequences and 2 attention checks in shuffled order,
with probes shuffled inside each run. Orders depend only on (seed, session),
so session 7 is the same for every LLM and both stimulus versions. Half the
sessions hear that a rule may use "the new card alone" first, half "the card
before it" first, because that order could itself favour one kind of rule.

How probes are asked (`PROBES`):
  together  one message per sequence, all eight probes, then the rule
  single    one message per probe, as a person would see them
  fresh     as `single`, but every probe is its own new conversation
`together` and `single` keep one conversation for the whole session.

A session is saved after every reply, so a stopped run resumes where it was.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from src.eleusis.learners import Item
from src.eleusis.rules import card_name, tile_name

VERSIONS = ("cards", "tiles")
PROBES = ("together", "single", "fresh")
MAX_TRIES = 4  # draws per message before a session is given up
MAX_REDRAWS = 10  # unreadable replies per run of a session before it is given up
MAX_REPLY = 4000  # characters; a longer reply is a model stuck repeating itself
NAME = {"cards": card_name, "tiles": tile_name}
_THING = {"cards": "card", "tiles": "tile"}
_STIMULI = {
    "cards": "The cards come from a standard 52-card deck. Ranks run from ace (1), the lowest, "
             "to king (13), the highest.",
    "tiles": "There are 52 different tiles. Each has a size from 1 (the smallest) to 13 (the "
             "largest) and one of four designs: solid circle, solid star, striped triangle or "
             "striped square."}


def instructions(version: str, sequential_first: bool) -> str:
    t = _THING[version]
    alone, before = f"on the new {t} alone", f"on how the new {t} compares with the {t} before it"
    first, second = (before, alone) if sequential_first else (alone, before)
    return f"""You will see short sequences of {t}s. {_STIMULI[version]}

Each sequence has its own hidden rule, which decides whether a {t} is accepted as the next {t}. The rule may depend {first}, {second}, or on both.

Each sequence begins with a starter {t}. The starter is dealt at random and the rule does not judge it. You then see the {t}s that were accepted after it, in order. Sometimes you also see a {t} that was rejected.

Your job is to judge whether the rule would accept or reject some new {t}s. Judge each one on its own: your judgements do not add {t}s to the sequence. Some of them come after a new starter {t}, with the same rule still in force.

Several rules may fit what you see. Go with whatever seems most likely to you. You will not be told whether you were right.

Answer in exactly the format each message asks for, and add nothing else."""


@dataclass(frozen=True)
class Turn:
    """One message. `asks` holds probe positions in `item.pairs` order, and
    `numbers` the labels they carry in the message."""

    prompt: str
    asks: tuple[int, ...]
    numbers: tuple[int, ...]
    rule: bool
    new_conversation: bool


def plan_session(tests: list[Item], checks: list[Item], seed: int, session: int) -> list[dict]:
    """Sequences in order; `order` lists probe positions as shown."""
    rng = np.random.default_rng([seed, session])
    pool = [(it, False) for it in tests] + [(it, True) for it in checks]
    out = []
    for i in rng.permutation(len(pool)):
        it, check = pool[i]
        k, n = len(it.probes), len(it.probes) + len(it.new_probes)
        order = [int(j) for j in rng.permutation(k)] + [int(j) for j in k + rng.permutation(n - k)]
        out.append({"label": it.label, "check": check, "item": it, "order": order})
    return out


def _shown(item: Item, version: str) -> str:
    t, name = _THING[version], NAME[version]
    lines = [f"Starter {t}: {name(item.run[0])}",
             f"Accepted after it, in order: {', '.join(name(c) for c in item.run[1:])}"]
    if item.rejected:
        lines.append(f"Offered after {name(item.run[-1])} and rejected: "
                     f"{', '.join(name(c) for c in item.rejected)}")
    return "\n".join(lines)


def turns(item: Item, order: list[int], version: str, probes: str, position: int, total: int) -> list[Turn]:
    t, name = _THING[version], NAME[version]
    cards, k = item.probes + item.new_probes, len(item.probes)
    n = len(cards)
    title = f"Sequence {position} of {total}. This sequence has its own rule.\n\n"
    head = title + _shown(item, version)
    new = (f"Now a new run begins under the same rule. Its starter {t}, dealt at random, "
           f"is {name(item.new_starter)}.")
    say_rule = "Rule: <your best guess at the rule, in one sentence>"

    if probes == "together":
        def listing(js, start):
            return "\n".join(f"{start + i}. {name(cards[j])}" for i, j in enumerate(js))
        text = (f"{head}\n\nWould each of these {t}s be accepted straight after {name(item.run[-1])}?\n"
                f"{listing(order[:k], 1)}\n\n{new} Would each of these {t}s be accepted straight "
                f"after {name(item.new_starter)}?\n{listing(order[k:], k + 1)}\n\n"
                f"Reply with one line per {t}, then the rule:\n"
                f"1: accept or reject\n...\n{n}: accept or reject\n{say_rule}")
        return [Turn(text, tuple(order), tuple(range(1, n + 1)), True, False)]

    fresh, out = probes == "fresh", []
    # In `fresh`, no message may refer to an earlier one.
    base = _shown(item, version) if fresh else head
    for i, j in enumerate(order):
        after = item.run[-1] if j < k else item.new_starter
        lead = [base] if fresh or i == 0 else []
        if j >= k and (fresh or i == k):
            lead.append(new)
        ask = (f"Would this {t} be accepted straight after {name(after)}?\n{i + 1}. {name(cards[j])}\n\n"
               f"Reply with one line:\n{i + 1}: accept or reject")
        out.append(Turn("\n\n".join(lead + [ask]), (j,), (i + 1,), False, fresh))
    ask = f"What is the rule for this sequence?\n\nReply with one line:\n{say_rule}"
    out.append(Turn(f"{base}\n\n{ask}" if fresh else ask, (), (), True, fresh))
    return out


_LINE = re.compile(r"^\W*(\d+)\b(.*)$")
_VERDICT = re.compile(r"\b(accept|reject)(?:ed|s)?\b", re.I)
_RULE = re.compile(r"^\W*rule\b\W*(.*)$", re.I)


def parse(text: str | None, turn: Turn) -> tuple[list[int], str | None]:
    """Answers (1 = accept) in the order asked, and the stated rule.

    Raises ValueError unless every probe has exactly one clear answer."""
    if len(text or "") > MAX_REPLY:
        raise ValueError(f"runaway reply of {len(text):,} characters")
    answers: dict[int, int] = {}
    rule = None
    for line in (text or "").splitlines():
        if m := _RULE.match(line):
            rule = m.group(1).strip().strip("*").strip() or rule
            continue
        m = _LINE.match(line)
        if not m or rule is not None:
            continue
        # Counted without word boundaries: "1: accept1: accept" is two verdicts.
        if len(re.findall("accept|reject", m.group(2), re.I)) > 1:
            raise ValueError(f"unclear answer: {line[:200]!r}")
        words = {w.lower() for w in _VERDICT.findall(m.group(2))}
        if not words:
            continue
        number = int(m.group(1))
        if number in answers or re.search(r"\bnot\b|n't\b", m.group(2), re.I):
            raise ValueError(f"unclear answer: {line!r}")
        answers[number] = int(words == {"accept"})
    if set(answers) != set(turn.numbers):
        raise ValueError(f"asked for {list(turn.numbers)}, got {sorted(answers)}")
    if turn.rule and not rule:
        raise ValueError("no rule stated")
    return [answers[i] for i in turn.numbers], rule if turn.rule else None


def _retryable(exc: Exception) -> bool:
    """Bad samples (RuntimeError from src/llm.py), rate limits, server errors."""
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return isinstance(exc, (RuntimeError, ValueError)) or code == 429 or (
        isinstance(code, int) and code >= 500)


def ask(client, messages: list[dict], system: str, turn: Turn,
        sleep: Callable[[float], None] = time.sleep) -> dict:
    """Send one message, drawing again if the reply cannot be read."""
    failed = []
    for attempt in range(MAX_TRIES):
        start, reply, usage = time.time(), None, {}
        try:
            r = client.chat(messages, system)
            reply, usage = r.text, r.usage
            answers, rule = parse(reply, turn)
        except Exception as exc:  # noqa: BLE001 - sorted by _retryable
            failed.append({"reply": reply and reply[:MAX_REPLY], "length": len(reply or ""),
                           "usage": usage, "error": f"{type(exc).__name__}: {exc}"[:500]})
            if not _retryable(exc) or attempt == MAX_TRIES - 1:
                exc.failed_replies = failed
                raise
            if not isinstance(exc, ValueError):
                sleep(5 * 3 ** attempt)
            continue
        return {"prompt": turn.prompt, "reply": reply, "answers": answers, "rule": rule,
                "usage": r.usage, "seconds": round(time.time() - start, 1), "failed": failed}
    raise AssertionError("unreachable")


def _write(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, path)


def run_session(client, tests: list[Item], checks: list[Item], header: dict, path: Path) -> dict:
    """Run or resume one session. `header` needs version, probes, seed and
    session; anything else in it (LLM settings) is stored and must match on
    resuming, so one file never mixes settings."""
    version, probes = header["version"], header["probes"]
    system = instructions(version, sequential_first=header["session"] % 2 == 1)
    plan = plan_session(tests, checks, header["seed"], header["session"])
    all_turns = [turns(p["item"], p["order"], version, probes, i + 1, len(plan))
                 for i, p in enumerate(plan)]
    record = {**header, "instructions": system, "complete": False, "error": None,
              "sequences": [{"label": p["label"], "check": p["check"], "order": p["order"],
                             "turns": []} for p in plan]}
    if path.exists():
        old = json.loads(path.read_text())
        same = all(old.get(k) == v for k, v in {**header, "instructions": system}.items())
        prompts = [[t["prompt"] for t in s["turns"]] for s in old["sequences"]]
        if not same or any(got != [t.prompt for t in want[:len(got)]]
                           for got, want in zip(prompts, all_turns)):
            raise ValueError(f"{path} was run with other settings, items or prompts; use a new --out")
        if old["complete"]:
            return old
        for s, want in zip(old["sequences"], all_turns):
            for t, turn in zip(s["turns"], want):
                try:
                    parse(t["reply"], turn)
                except ValueError as exc:
                    raise ValueError(f"{path} holds a reply that cannot be read ({exc}); "
                                     "use a new --out") from exc
        record = {**old, "error": None}

    messages: list[dict] = []
    redraws = 0
    for seq, wanted in zip(record["sequences"], all_turns):
        for i, turn in enumerate(wanted):
            if turn.new_conversation:
                messages = []
            messages.append({"role": "user", "content": turn.prompt})
            if i >= len(seq["turns"]):
                try:
                    seq["turns"].append(ask(client, messages, system, turn))
                    redraws += len(seq["turns"][-1]["failed"])
                    if redraws > MAX_REDRAWS:
                        raise RuntimeError(f"stopped after {redraws} redraws in one session")
                except Exception as exc:
                    record["error"] = {"message": f"{type(exc).__name__}: {exc}"[:500],
                                       "sequence": seq["label"],
                                       "failed": getattr(exc, "failed_replies", [])}
                    _write(path, record)
                    raise
                _write(path, record)
            messages.append({"role": "assistant", "content": seq["turns"][i]["reply"]})
        # Answers back in `item.pairs` order, whatever order they were shown in.
        by_probe = {j: a for turn, t in zip(wanted, seq["turns"]) for j, a in zip(turn.asks, t["answers"])}
        seq["answers"] = [by_probe[j] for j in range(len(by_probe))]
        seq["rule"] = seq["turns"][-1]["rule"]
    record["complete"] = True
    _write(path, record)
    return record

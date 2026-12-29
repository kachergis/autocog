"""The pilot's subjects: five LLMs, and simulated ones for dry runs.

The LLMs are the ones behind the paper's runs, at the reasoning settings
those runs used. Temperature is 1 for all, because GPT-5.6 and Opus 5 accept
nothing else and sessions should vary for the same reason in every LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from src.eleusis.learners import BIASES, Evidence, Item, posterior
from src.eleusis.rules import N_CARDS, card_name, language, tile_name

LLMS: dict[str, dict] = {
    "gemini": {"provider": "gemini", "model": "gemini-3.1-pro-preview", "thinking_budget": 8096},
    "opus": {"provider": "anthropic", "model": "claude-opus-5"},
    "gpt": {"provider": "openai", "model": "gpt-5.6-sol"},
    "deepseek": {"provider": "openrouter", "model": "deepseek/deepseek-v4-pro-0813",
                 "reasoning_effort": "max"},
    "glm": {"provider": "openrouter", "model": "z-ai/glm-5.3", "reasoning_effort": "high"},
}
TEMPERATURE = 1.0
KEYS = {"gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "anthropic": ("ANTHROPIC_API_KEY",),
        "openai": ("OPENAI_API_KEY",), "openrouter": ("OPENROUTER_API_KEY",)}

# Learners with known biases (`BIASES` order), to test the whole pipeline.
SIMULATED: dict[str, tuple[float, ...]] = {
    "sim-static": (4.0, -2.0, 0.5, 0.0),
    "sim-sequential": (4.0, 2.0, 0.5, 0.0),
}


def settings(name: str) -> dict:
    """What is stored with each session, and must match to resume it."""
    if name in SIMULATED:
        return {"provider": "simulated", "biases": dict(zip(BIASES, SIMULATED[name]))}
    return {**LLMS[name], "temperature": TEMPERATURE}


def make_subject(name: str, session: int):
    if name in SIMULATED:
        return SimulatedSubject(SIMULATED[name], session)
    # Imported here so that dry runs and analysis need no LLM packages.
    from src.config import LLMConfig
    from src.llm import make_client
    return make_client(LLMConfig(**settings(name)))


@dataclass
class _Reply:
    text: str
    usage: dict = field(default_factory=dict)


class SimulatedSubject:
    """A rule learner that reads the same messages an LLM gets.

    It knows only the text, so a dry run also checks that the messages hold
    what is needed to answer. It draws one rule per sequence and errs on 3%
    of answers. A share of its replies is unreadable, to exercise retries."""

    CARDS = {f(i): i for f in (card_name, tile_name) for i in range(N_CARDS)}
    NAME = re.compile("|".join(sorted(map(re.escape, CARDS), key=len, reverse=True)))
    ERROR, UNREADABLE = 0.03, 0.03

    def __init__(self, biases: tuple[float, ...], session: int):
        self.biases, self.session = np.array(biases), session
        self.rng = np.random.default_rng([session, 7])

    def _find(self, text: str) -> list[int]:
        return [self.CARDS[m] for m in self.NAME.findall(text)]

    def chat(self, messages: list[dict], system: str, response_schema=None) -> _Reply:
        said = [m["content"] for m in messages if m["role"] == "user"]
        start = max(i for i, text in enumerate(said) if "Starter " in text)
        lines = "\n".join(said[start:]).splitlines()
        run, rejected = [], []
        for line in lines:
            if line.startswith("Starter "):
                run = self._find(line)
            elif line.startswith("Accepted after"):
                run += self._find(line)
            elif line.startswith("Offered after"):
                rejected = self._find(line)[1:]
        last, asked = run[-1], []
        for line in said[-1].splitlines():
            if m := re.match(r"(\d+)\. ", line):
                asked.append((int(m[1]), last, self._find(line)[0]))
            elif "straight after" in line:
                last = self._find(line)[-1]
        ev = Evidence.of(Item(tuple(run), tuple(rejected), (0,), 0, ()))  # probe unused
        # The same evidence always yields the same rule within a session.
        draw = np.random.default_rng([self.session, *run])
        rule = int(draw.choice(ev.fits, p=posterior(ev, self.biases)))
        lang = language()
        out = []
        for number, before, new in asked:
            yes = bool(lang.accepts[rule, before, new]) != (self.rng.random() < self.ERROR)
            out.append(f"{number}: {'accept' if yes else 'reject'}")
        if "Rule: <" in said[-1]:
            out.append(f"Rule: {lang.names[rule]}")
        if self.rng.random() < self.UNREADABLE:
            out = ["I am not sure."]
        return _Reply("\n".join(out), {"input_tokens": sum(len(s) for s in said) // 4,
                                       "output_tokens": len(out) * 4})

"""Tests for the Eleusis LLM runner: prompts, parsing, resuming, analysis.

1. The messages hold exactly the item's cards, in both wordings and all formats.
2. Parsing accepts common variants and refuses anything ambiguous.
3. A stopped session resumes with the same messages; a changed one refuses.
4. End to end: simulated learners that read only the text are recovered.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.eleusis.items import load
from src.eleusis.learners import Evidence
from src.eleusis.session import (MAX_REDRAWS, MAX_TRIES, NAME, PROBES, VERSIONS, Turn, ask, instructions, parse,
                                 plan_session, run_session, turns)
from src.eleusis.subjects import LLMS, SimulatedSubject, make_subject, settings

TESTS, CHECKS = load()


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / "eleusis" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def header(**kw):
    return {"llm": "x", "settings": {}, "version": "cards", "probes": "together", "session": 0,
            "seed": 0, "items": "id", **kw}


class Scripted:
    """Accepts everything; `replies` override the first few answers."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, system):
        self.seen.append([dict(m) for m in messages])
        r = self.replies.pop(0) if self.replies else None
        if isinstance(r, Exception):
            raise r
        if r is None:
            r = "\n".join(f"{i}: accept" for i in range(1, 9)) + "\nRule: anything goes"
        return SimpleNamespace(text=r, usage={"input_tokens": 1})


# --- messages ---------------------------------------------------------------

def test_plan_is_a_shuffle_shared_by_llms_and_versions():
    plan = plan_session(TESTS, CHECKS, 0, 3)
    assert sorted(p["label"] for p in plan) == sorted(i.label for i in TESTS + CHECKS)
    assert sum(p["check"] for p in plan) == 2
    for p in plan:
        assert sorted(p["order"][:5]) == list(range(5)) and sorted(p["order"][5:]) == [5, 6, 7]
    assert plan == plan_session(TESTS, CHECKS, 0, 3) != plan_session(TESTS, CHECKS, 0, 4)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("probes", PROBES)
def test_messages_show_the_items_cards(version, probes):
    name = NAME[version]
    for it in TESTS + CHECKS:
        order = plan_session([it], [], 0, 0)[0]["order"]
        ts = turns(it, order, version, probes, 1, 1)
        assert [j for t in ts for j in t.asks] == order
        assert [n for t in ts for n in t.numbers] == list(range(1, 9))
        assert [t.rule for t in ts] == [False] * (len(ts) - 1) + [True]
        assert len(ts) == (1 if probes == "together" else 9)
        cards = it.probes + it.new_probes
        text = "\n".join(t.prompt for t in ts)
        for n, j in enumerate(order, 1):
            assert f"\n{n}. {name(cards[j])}\n" in text
        assert f"in order: {', '.join(name(c) for c in it.run[1:])}" in text
        assert ("rejected: " in text) == bool(it.rejected)
        assert "Eleusis" not in text + instructions(version, True)


def test_fresh_messages_stand_alone():
    it = TESTS[0]
    ts = turns(it, list(range(8)), "cards", "fresh", 2, 14)
    for t in ts:
        assert t.new_conversation and "Starter card: A♥" in t.prompt and "Sequence 2" not in t.prompt
    assert all(("new run" in t.prompt) == (min(t.asks) >= 5) for t in ts[:-1])


def test_instruction_order_is_counterbalanced():
    a, b = instructions("cards", False), instructions("cards", True)
    assert sorted(a.replace(",", "")) == sorted(b.replace(",", "")) and a != b
    assert a.index("card alone") < a.index("compares") and b.index("card alone") > b.index("compares")


# --- parsing ----------------------------------------------------------------

TWO = Turn("", (3, 0), (1, 2), True, False)


@pytest.mark.parametrize("text", [
    "1: accept\n2: reject\nRule: red", "**1:** Accept\n**2:** Reject\n\n**Rule:** red",
    "1. 5♠: accepted\n2. 6♣ - rejected\n- Rule: red", "Sure.\n1) ACCEPT\n2) REJECT\nRULE: red"])
def test_parse_variants(text):
    assert parse(text, TWO) == ([1, 0], "red")


@pytest.mark.parametrize("text", [
    None, "", "1: accept\nRule: red", "1: accept\n2: reject", "1: accept or reject\n2: reject\nRule: red",
    "1: accept\n1: reject\n2: reject\nRule: red", "1: accept\n2: reject\n3: accept\nRule: red",
    "1: would not accept\n2: reject\nRule: red", "1: accept\n2: reject\nRule:",
    # A model stuck repeating itself, as GLM-5.3 did with one probe per message.
    "1: accept1: accept1: reject\n2: reject\nRule: red", "1: reject1: reject1: rej\n2: reject\nRule: red",
    "1: accept\n2: reject\nRule: " + "red " * 2000])
def test_parse_refuses_unclear_replies(text):
    with pytest.raises(ValueError):
        parse(text, TWO)


def test_parse_ignores_numbers_after_the_rule():
    assert parse("1: accept\n2: reject\nRule: red\n1: reject", TWO) == ([1, 0], "red")


# --- retries and resuming ---------------------------------------------------

def test_ask_redraws_bad_replies_but_not_fatal_errors():
    class RateLimit(Exception):
        status_code = 429

    class Denied(Exception):
        status_code = 401

    good, waits = "1: accept\n2: reject\nRule: red", []
    out = ask(Scripted("hm", RateLimit("slow down"), good), [], "", TWO, waits.append)
    assert out["answers"] == [1, 0] and len(out["failed"]) == 2 and out["failed"][0]["reply"] == "hm"
    assert len(waits) == 1  # unreadable replies are redrawn at once
    client = Scripted(Denied("no key"), good)
    with pytest.raises(Denied):
        ask(client, [], "", TWO, waits.append)
    assert len(client.seen) == 1
    client = Scripted(*["hm"] * 9)
    with pytest.raises(ValueError):
        ask(client, [], "", TWO, waits.append)
    assert len(client.seen) == MAX_TRIES


def test_answers_are_stored_in_item_order(tmp_path):
    truth = {it.label: Evidence.of(it).votes[0].astype(int) for it in TESTS + CHECKS}

    class ByRule(Scripted):
        def chat(self, messages, system):
            p = plan_session(TESTS, CHECKS, 0, 0)[len(self.seen)]
            y = truth[p["label"]][p["order"]]
            self.replies = ["\n".join(f"{n}: {'accept' if v else 'reject'}" for n, v in enumerate(y, 1))
                            + "\nRule: r"]
            return super().chat(messages, system)

    rec = run_session(ByRule(), TESTS, CHECKS, header(), tmp_path / "s.json")
    assert all(s["answers"] == list(truth[s["label"]]) for s in rec["sequences"])


def test_stopped_session_resumes_where_it_was(tmp_path):
    path, whole = tmp_path / "s.json", Scripted()
    run_session(whole, TESTS, CHECKS, header(), tmp_path / "whole.json")
    ok = "\n".join(f"{i}: accept" for i in range(1, 9)) + "\nRule: anything goes"
    broken = Scripted(ok, ok, KeyError("boom"))
    with pytest.raises(KeyError):
        run_session(broken, TESTS, CHECKS, header(), path)
    saved = json.loads(path.read_text())
    assert not saved["complete"] and "boom" in saved["error"]["message"]
    rest = Scripted()
    done = run_session(rest, TESTS, CHECKS, header(), path)
    assert done["complete"] and done["error"] is None
    assert rest.seen == whole.seen[2:]
    again = Scripted()
    assert run_session(again, TESTS, CHECKS, header(), path) == done and not again.seen


def test_repeated_answers_never_enter_the_conversation(tmp_path):
    """One such reply, 393,000 characters long, was resent with every later message."""
    stuck = "1: accept" * 40_000
    client = Scripted(stuck, "1: accept")
    chat = client.chat
    client.chat = lambda m, s: chat(m, s) if client.replies else SimpleNamespace(
        text="Rule: any" if "What is the rule" in m[-1]["content"]
        else m[-1]["content"].rsplit("\n", 1)[1].replace("accept or reject", "accept"), usage={"output_tokens": 5})
    done = run_session(client, TESTS, CHECKS, header(probes="single"), tmp_path / "s.json")
    first = done["sequences"][0]["turns"][0]
    assert first["reply"] == "1: accept" and len(first["failed"]) == 1
    assert first["failed"][0]["usage"] == {"input_tokens": 1}
    assert (tmp_path / "s.json").stat().st_size < 200_000  # the runaway is stored cut short
    assert script("run_llms").tokens(done)["input_tokens"] == 2  # redrawn replies are paid for too


def test_a_session_stops_after_too_many_redraws(tmp_path):
    good = "\n".join(f"{i}: accept" for i in range(1, 9)) + "\nRule: anything goes"
    client = Scripted(*["hm", "hm", good] * 14)
    with pytest.raises(RuntimeError, match="redraw"):
        run_session(client, TESTS, CHECKS, header(), tmp_path / "s.json")
    assert len(client.seen) <= 1.5 * (MAX_REDRAWS + MAX_TRIES)
    saved = json.loads((tmp_path / "s.json").read_text())
    assert not saved["complete"] and "redraw" in saved["error"]["message"]


def test_resuming_refuses_saved_replies_that_are_no_longer_readable(tmp_path):
    path = tmp_path / "s.json"
    with pytest.raises(KeyError):
        run_session(Scripted(None, None, KeyError("boom")), TESTS, CHECKS, header(), path)
    saved = json.loads(path.read_text())
    saved["sequences"][0]["turns"][0]["reply"] = "1: accept1: accept"
    path.write_text(json.dumps(saved))
    client = Scripted()
    with pytest.raises(ValueError, match="cannot be read"):
        run_session(client, TESTS, CHECKS, header(), path)
    assert not client.seen


@pytest.mark.parametrize("change", [{"settings": {"model": "other"}}, {"items": "other"}, {"seed": 1}])
def test_resuming_with_other_settings_refuses(tmp_path, change):
    path = tmp_path / "s.json"
    run_session(Scripted(), TESTS, CHECKS, header(), path)
    with pytest.raises(ValueError, match="other settings"):
        run_session(Scripted(), TESTS, CHECKS, header(**change), path)


def test_fresh_probes_carry_no_history(tmp_path):
    client = SimulatedSubject((4, 0, 0.5, 0), 0)
    sizes, chat = [], client.chat
    client.chat = lambda messages, system: (sizes.append(len(messages)), chat(messages, system))[1]
    run_session(client, TESTS, CHECKS, header(probes="fresh"), tmp_path / "s.json")
    assert set(sizes) == {1}


# --- subjects ---------------------------------------------------------------

def test_llm_settings_are_valid():
    from src.config import LLMConfig
    for name in LLMS:
        cfg = LLMConfig(**settings(name))
        assert cfg.temperature == 1.0 and cfg.model == LLMS[name]["model"]


def test_real_clients_receive_the_conversation(monkeypatch):
    """Needs the LLM packages; each request goes to a fake SDK."""
    pytest.importorskip("anthropic")
    import src.llm as llm
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(key, "test")
    sent = {}

    def record(name):
        def call(*args, **kw):
            sent[name] = kw
            raise KeyError("stop before the network")
        return call

    messages = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"}]
    for name in LLMS:
        client = make_subject(name, 0)
        monkeypatch.setattr(llm, "_call_with_retry", record(name))
        with pytest.raises(KeyError):
            client.chat(messages, "sys")
        monkeypatch.undo()
        for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.setenv(key, "test")
    assert set(sent) == set(LLMS)
    assert sent["deepseek"]["extra_body"]["reasoning"] == {"effort": "max"}
    assert sent["glm"]["extra_body"]["reasoning"] == {"effort": "high"}
    assert [m["role"] for m in sent["gpt"]["messages"]] == ["system", "user", "assistant", "user"]
    assert len(sent["gemini"]["contents"]) == 3 and sent["gemini"]["config"].temperature == 1.0


# --- analysis ---------------------------------------------------------------

def test_reliability_limits():
    f = script("analyse_llms").reliability
    rng = np.random.default_rng(0)
    pattern = rng.integers(0, 2, 96)
    assert f(np.tile(pattern, (10, 1))) == pytest.approx(1)
    assert abs(f(rng.integers(0, 2, (10, 96)))) < 0.5
    assert np.isnan(f(pattern[None]))


@pytest.mark.parametrize("probes", ["together", "single"])
def test_end_to_end_recovers_simulated_learners(tmp_path, probes):
    import pandas as pd
    runs, out = tmp_path / "runs", tmp_path / "tables"
    assert script("run_llms").main(["--out", str(runs), "--llms", "sim-static", "sim-sequential",
                                    "--sessions", "6", "--probes", probes]) == 0
    assert script("analyse_llms").main(["--runs", str(runs), "--out", str(out)]) == 0
    g = pd.read_csv(out / "groups.csv").set_index(["llm", "version"])
    assert (g.sessions == 6).all() and (g.checks > 0.9).all() and (g.rule_model == "commit").all()
    assert (g.gain_over_similarity > 0).all() and (g.gain_over_base_rate > 0).all()
    for v in VERSIONS:
        assert g.loc[("sim-static", v), "sequential"] < -0.7
        assert g.loc[("sim-sequential", v), "sequential"] > 0.7
    assert len(pd.read_csv(out / "rules.csv")) == 2 * 2 * 6 * 14


def test_runner_stops_without_keys(tmp_path, monkeypatch, capsys):
    m = script("run_llms")
    monkeypatch.setitem(__import__("sys").modules, "dotenv", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert m.main(["--out", str(tmp_path), "--llms", "gpt", "--sessions", "1"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err and not list(tmp_path.iterdir())


def test_guessing_subject_fails_the_go_test(tmp_path, monkeypatch):
    import pandas as pd
    run, analyse = script("run_llms"), script("analyse_llms")

    class Guesser(Scripted):
        def __init__(self, session):
            super().__init__()
            self.rng = np.random.default_rng(session)

        def chat(self, messages, system):
            y = self.rng.integers(0, 2, 8)
            self.replies = ["\n".join(f"{i}: {('reject', 'accept')[v]}" for i, v in enumerate(y, 1)) + "\nRule: no idea"]
            return super().chat(messages, system)

    monkeypatch.setattr(run, "make_subject", lambda name, session: Guesser(session))
    args = ["--out", str(tmp_path / "r"), "--llms", "sim-static", "--versions", "cards", "--sessions"]
    for n, verdict in ((3, "too few sessions"), (8, "no")):
        assert run.main(args + [str(n)]) == 0
        assert analyse.main(["--runs", str(tmp_path / "r"), "--out", str(tmp_path / "t")]) == 0
        g = pd.read_csv(tmp_path / "t" / "groups.csv").iloc[0]
        assert g.go == verdict and g.sessions == n and g.checks < 0.8

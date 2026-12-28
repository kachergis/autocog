"""Building, checking and storing the pilot's items.

A test item is a dealt starter, three accepted cards, sometimes one rejected
card, then eight probes: five that continue the run and three that start a
new run under the same rule from another dealt starter. `problems` lists
every way an item breaks the design rules; `set_problems` does so for a set.

Probes and sequences are chosen to be sensitive to the four biases: each
candidate's predicted answers are regressed on the biases over a spread of
learners, and the information those slopes carry is maximised (D-optimality).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.eleusis.learners import BIASES, RANGES, Evidence, Item, posterior
from src.eleusis.rules import N_CARDS, card, card_name, language, tile_name

ITEMS_PATH = Path(__file__).with_name("items_v1.json")
N_NEXT, N_NEW, N_ACCEPTED = 5, 3, 3
FAMILIES = ("colour", "suit", "parity", "range", "direction", "colour change", "suit change",
            "parity change", "step", "distance")
MIN_FAMILY, MAX_RULE, MAX_UNUSED = 2, 4, 3
# Rules that copy a static rule for a whole run; only new runs test them.
TWINS = ("same colour", "same suit", "same parity")
MAX_SAME = 2  # probes in one context with the same answers from every fitting simple rule


def fitting_simple(item: Item) -> list[int]:
    lang = language()
    ok = lang.consistent(list(item.run), list(item.rejected))
    return [int(h) for h in np.flatnonzero(ok & lang.simple)]


def _votes(item: Item, rules: list[int]) -> np.ndarray:
    last, new = item.pairs
    return language().accepts[rules][:, last, new].astype(int)


def problems(item: Item, check: bool = False) -> list[str]:
    """Broken design rules; `check` = an attention check, not a test item."""
    lang, out = language(), []
    shown = list(item.run) + list(item.rejected) + [item.new_starter]
    cards = shown + list(item.probes) + list(item.new_probes)
    if len(set(cards)) != len(cards):
        out.append("a card appears twice")
    if check:
        fits = np.flatnonzero(lang.consistent(list(item.run), list(item.rejected)))
        if len(fits) != 1:
            out.append(f"{len(fits)} rules fit an attention check")
        elif _votes(item, fits).sum() != 4:
            out.append("attention check is not half accept, half reject")
        return out
    simple = fitting_simple(item)
    seq = [lang.sequential[h] for h in simple]
    if not (0 in seq and 1 in seq):
        out.append("needs a static and a sequential simple rule")
    if not 2 <= len(simple) <= 6:
        out.append(f"{len(simple)} simple rules fit")
    if not simple:
        return out
    V = _votes(item, simple)
    if len({v.tobytes() for v in V}) != len(V):
        out.append("two simple rules give the same answers to every probe")
    if (V.sum(1) == 0).any() or (V.sum(1) == V.shape[1]).any():
        out.append("a simple rule accepts all probes or none")
    for part in (V[:, :len(item.probes)], V[:, len(item.probes):]):
        if max(Counter(c.tobytes() for c in part.T).values()) > MAX_SAME:
            out.append("more than two probes are near-duplicates")
    if not 0.25 <= V.mean() <= 0.75:
        out.append("probes are lopsided")
    return out


def set_problems(items: list[Item]) -> list[str]:
    lang, fam, rule = language(), Counter(), Counter()
    for it in items:
        simple = fitting_simple(it)
        rule.update(lang.names[h] for h in simple)
        fam.update({lang.parts[h][0].family for h in simple})
    out = [f"{f} fits only {fam[f]} items" for f in FAMILIES if fam[f] < MIN_FAMILY]
    out += [f"{r} fits {n} items" for r, n in rule.items() if n > MAX_RULE]
    out += [f"{r} never fits" for r in TWINS if not rule[r]]
    unused = int(lang.simple.sum()) - len(rule)
    out += ["a simple rule is unused"] * max(unused - MAX_UNUSED, 0)
    sets = Counter(tuple(fitting_simple(it)) for it in items)
    out += ["two items fit the same simple rules" for n in sets.values() if n > 1]
    if abs(rule["red"] - rule["black"]) > 1:
        out.append("red and black are unbalanced")
    n_rej = sum(bool(it.rejected) for it in items)
    if abs(n_rej - len(items) / 2) > 1:
        out.append(f"{n_rej} items have a rejected card")
    return out


def _learner_spread(n: int = 128) -> np.ndarray:
    lo, hi = np.array([RANGES[b] for b in BIASES]).T
    return np.random.default_rng(0).uniform(lo, hi, (n, len(BIASES)))


_SPREAD = _learner_spread()
_DESIGN = np.column_stack([np.ones(len(_SPREAD)),
                           (_SPREAD - _SPREAD.mean(0)) / _SPREAD.std(0)])


def _slopes(item: Item) -> np.ndarray:
    """(probes, biases): change in accept probability per SD of each bias."""
    ev = Evidence.of(item)
    return np.linalg.lstsq(_DESIGN, posterior(ev, _SPREAD) @ ev.votes, rcond=None)[0][1:].T


def information(item: Item) -> np.ndarray:
    S = _slopes(item)
    return S.T @ S


def _logdet(M: np.ndarray) -> float:
    return float(np.linalg.slogdet(M + 1e-3 * np.eye(len(M)))[1])


def _pick(slopes: np.ndarray, votes: np.ndarray, cards: list[int], k: int, M: np.ndarray,
          split: set) -> tuple[list[int], np.ndarray, set] | None:
    """Greedy probes: first separate pairs of simple rules, then add
    information, with at most `MAX_SAME` probes per answer pattern."""
    chosen: list[int] = []
    used: Counter = Counter()
    pattern = [v.tobytes() for v in votes.T]
    for _ in range(k):
        def gain(j):
            new = {(a, b) for a in range(len(votes)) for b in range(a) if votes[a, j] != votes[b, j]}
            return 2.0 * len(new - split) + _logdet(M + np.outer(slopes[j], slopes[j]))
        open_ = [j for j in range(len(cards)) if cards[j] not in chosen and used[pattern[j]] < MAX_SAME]
        if not open_:
            return None
        j = max(open_, key=gain)
        chosen.append(cards[j])
        used[pattern[j]] += 1
        M = M + np.outer(slopes[j], slopes[j])
        split = split | {(a, b) for a in range(len(votes)) for b in range(a) if votes[a, j] != votes[b, j]}
    return chosen, M, split


def _draw_run(rng: np.random.Generator, rule: int, n_accepted: int) -> list[int] | None:
    accepts, run = language().accepts[rule], [int(rng.integers(N_CARDS))]
    for _ in range(n_accepted):
        options = [c for c in np.flatnonzero(accepts[run[-1]]) if c not in run]
        if not options:
            return None
        run.append(int(rng.choice(options)))
    return run


def candidate(rng: np.random.Generator) -> Item | None:
    """One random sequence with its best probes, or None if it breaks a rule."""
    lang = language()
    pool = np.flatnonzero(lang.simple) if rng.random() < 0.5 else np.arange(len(lang))
    rule = int(rng.choice(pool))
    run = _draw_run(rng, rule, N_ACCEPTED)
    if run is None:
        return None
    rejected = []
    if rng.random() < 0.5:
        no = [c for c in np.flatnonzero(~lang.accepts[rule, run[-1]]) if c not in run]
        rejected = [int(rng.choice(no))] if no else []
    ok = lang.consistent(run, rejected) & lang.simple
    seq = lang.sequential[ok]
    if not (2 <= ok.sum() <= 6 and 0 in seq and 1 in seq):
        return None
    simple, best = np.flatnonzero(ok), None
    free = [c for c in range(N_CARDS) if c not in run and c not in rejected]
    here = Item(tuple(run), tuple(rejected), tuple(free), free[0], ())
    picked = _pick(_slopes(here), _votes(here, simple), free, N_NEXT, np.zeros((4, 4)), set())
    if picked is None:
        return None
    probes, M, split = picked
    left = [c for c in free if c not in probes]
    for starter in rng.choice(left, 6, replace=False):
        cards = [c for c in left if c != starter]
        there = Item(tuple(run), tuple(rejected), (), int(starter), tuple(cards))
        picked = _pick(_slopes(there), _votes(there, simple), cards, N_NEW, M, split)
        if picked is None:
            continue
        new, M2, split2 = picked
        score = 2.0 * len(split2) + _logdet(M2)
        if best is None or score > best[0]:
            best = score, Item(tuple(run), tuple(rejected), tuple(probes), int(starter), tuple(new))
    return None if best is None or problems(best[1]) else best[1]


def candidates(seed: int, n_tries: int) -> list[Item]:
    rng = np.random.default_rng(seed)
    return [it for it in (candidate(rng) for _ in range(n_tries)) if it is not None]


def _set_scores(info: np.ndarray, fam: np.ndarray, rule: np.ndarray, rej: np.ndarray,
                sets: np.ndarray, n: int) -> np.ndarray:
    """Score of each summed set: information minus 3 per `set_problems` entry."""
    names = np.array(language().names)[language().simple]
    twins, red, black = np.isin(names, TWINS), names == "red", names == "black"
    broken = ((fam < MIN_FAMILY).sum(-1) + (rule > MAX_RULE).sum(-1) + (abs(rej - n / 2) > 1)
              + (rule[..., twins] == 0).sum(-1) + (sets > 1).sum(-1)
              + np.maximum((rule == 0).sum(-1) - MAX_UNUSED, 0)
              + (abs(rule[..., red].sum(-1) - rule[..., black].sum(-1)) > 1))
    return np.linalg.slogdet(info + 1e-3 * np.eye(info.shape[-1]))[1] - 3.0 * broken


def choose_set(pool: list[Item], n: int, seed: int = 0, sweeps: int = 10) -> list[Item]:
    """Swap items in and out until no swap improves the set."""
    lang, simple = language(), [fitting_simple(it) for it in pool]
    info = np.array([information(it) for it in pool])
    rule = np.zeros((len(pool), len(lang)), int)
    for i, hs in enumerate(simple):
        rule[i, hs] = 1
    rule = rule[:, lang.simple]
    fam = np.array([[any(lang.parts[h][0].family == f for h in hs) for f in FAMILIES]
                    for hs in simple]).astype(int)
    rej = np.array([bool(it.rejected) for it in pool]).astype(int)
    keys = {k: i for i, k in enumerate(dict.fromkeys(map(tuple, simple)))}
    sets = np.zeros((len(pool), len(keys)), int)
    sets[np.arange(len(pool)), [keys[tuple(hs)] for hs in simple]] = 1
    parts = (info, fam, rule, rej, sets)
    chosen = np.random.default_rng(seed).choice(len(pool), n, replace=False)
    best = _set_scores(*(x[chosen].sum(0) for x in parts), n)
    for _ in range(sweeps):
        before = best
        for slot in range(n):
            rest = np.delete(chosen, slot)
            s = _set_scores(*(x[rest].sum(0) + x for x in parts), n)
            s[rest] = -np.inf
            if s.max() > best + 1e-9:
                chosen[slot], best = int(s.argmax()), s.max()
        if best == before:
            break
    return [pool[i] for i in chosen]


def attention_check(rule_name: str, seed: int, n_accepted: int = 6, tries: int = 20000) -> Item:
    """A longer run that only one rule in the language fits.

    Impossible for a rule that implies another simple rule ("other colour"
    implies "other suit"), which raises."""
    lang, rng = language(), np.random.default_rng(seed)
    rule = lang.index(rule_name)
    for _ in range(tries):
        run = _draw_run(rng, rule, n_accepted)
        if run is None or lang.consistent(run).sum() != 1:
            continue
        free = [int(c) for c in rng.permutation(N_CARDS) if c not in run]
        starter, free = free[0], free[1:]

        def draw(last, yes, no, skip=()):
            ok = [c for c in free if lang.accepts[rule, last, c] and c not in skip][:yes]
            return [int(c) for c in rng.permutation(
                ok + [c for c in free if not lang.accepts[rule, last, c] and c not in skip][:no])]

        probes = draw(run[-1], 2, 3)
        new = draw(starter, 2, 1, probes)
        item = Item(tuple(run), (), tuple(probes), starter, tuple(new), f"check: {rule_name}")
        if len(probes) == N_NEXT and len(new) == N_NEW and not problems(item, check=True):
            return item
    raise ValueError(f"no sequence found that only {rule_name!r} fits")


def to_dict(item: Item) -> dict:
    lang = language()

    def both(cards):
        return {"cards": [card_name(c) for c in cards], "tiles": [tile_name(c) for c in cards]}

    return {"label": item.label, "run": both(item.run), "rejected": both(item.rejected),
            "probes": both(item.probes), "new_starter": both([item.new_starter]),
            "new_probes": both(item.new_probes),
            "simple_rules_that_fit": [lang.names[h] for h in fitting_simple(item)]}


def from_dict(d: dict) -> Item:
    def ids(key):
        return tuple(card(c) for c in d[key]["cards"])

    return Item(ids("run"), ids("rejected"), ids("probes"), ids("new_starter")[0], ids("new_probes"),
                d["label"])


def save(path: Path, test: list[Item], checks: list[Item], meta: dict) -> None:
    path.write_text(json.dumps({"meta": meta, "items": [to_dict(i) for i in test],
                                "attention_checks": [to_dict(i) for i in checks]},
                               ensure_ascii=False, indent=1) + "\n")


def load(path: Path = ITEMS_PATH) -> tuple[list[Item], list[Item]]:
    """(test items, attention checks)."""
    d = json.loads(Path(path).read_text())
    return [from_dict(i) for i in d["items"]], [from_dict(i) for i in d["attention_checks"]]

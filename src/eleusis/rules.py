"""The shared rule language for the Eleusis pilot.

A rule says which cards may follow which card. It is stored as its full
extension: a 52 x 52 boolean table `accepts[last, new]`. Static rules
("red") ignore the last card; sequential rules ("higher") compare the new
card with it. The language holds simple rules and every pair of them joined
by "and"; rules with the same extension are kept once, in simplest form.

The starter card of a run is dealt, not judged, so no rule applies to it.
That convention matters: in a run that began on red, "red" and "same colour
as the last card" accept exactly the same cards for ever. Only a second run
from a black starter separates them.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np

N_CARDS = 52
RANK = np.tile(np.arange(1, 14), 4)
SUIT = np.repeat(np.arange(4), 13)  # spades, hearts, diamonds, clubs
RED = np.isin(SUIT, [1, 2])

_SUIT_GLYPH = "♠♥♦♣"
_RANK_NAME = {1: "A", 11: "J", 12: "Q", 13: "K"}
# Abstract tiles with the same structure: 13 sizes, four shapes, two fills.
_TILE = ("solid circle", "striped triangle", "striped square", "solid star")


def card(name: str) -> int:
    """Index of a card written like '10♥' or 'J♠'."""
    ranks = {v: k for k, v in _RANK_NAME.items()}
    r = name[:-1]
    return _SUIT_GLYPH.index(name[-1]) * 13 + (ranks[r] if r in ranks else int(r)) - 1


def card_name(i: int) -> str:
    return f"{_RANK_NAME.get(int(RANK[i]), RANK[i])}{_SUIT_GLYPH[SUIT[i]]}"


def tile_name(i: int) -> str:
    return f"size {RANK[i]} {_TILE[SUIT[i]]}"


@dataclass(frozen=True)
class Simple:
    """A one-part rule. `feature` is what it looks at ('suit' covers colour)."""

    name: str
    family: str
    feature: str
    sequential: bool
    accepts: np.ndarray


def _simple_rules() -> list[Simple]:
    def static(name, family, feature, v):
        return Simple(name, family, feature, False, np.tile(v, (N_CARDS, 1)))

    def seq(name, family, feature, m):
        return Simple(name, family, feature, True, m)

    step = RANK[None, :] - RANK[:, None]
    same_col, same_suit = RED[None] == RED[:, None], SUIT[None] == SUIT[:, None]
    out = [
        static("red", "colour", "suit", RED), static("black", "colour", "suit", ~RED),
        static("even", "parity", "rank", RANK % 2 == 0), static("odd", "parity", "rank", RANK % 2 == 1),
        static("face card", "range", "rank", RANK > 10), static("number card", "range", "rank", RANK <= 10),
        static("above 7", "range", "rank", RANK > 7), static("7 or below", "range", "rank", RANK <= 7),
    ]
    out += [static(s, "suit", "suit", SUIT == i)
            for i, s in enumerate(("spades", "hearts", "diamonds", "clubs"))]
    out += [
        seq("higher", "direction", "rank", step > 0), seq("lower", "direction", "rank", step < 0),
        seq("same colour", "colour change", "suit", same_col),
        seq("other colour", "colour change", "suit", ~same_col),
        seq("same suit", "suit change", "suit", same_suit),
        seq("other suit", "suit change", "suit", ~same_suit),
        seq("same parity", "parity change", "rank", step % 2 == 0),
        seq("other parity", "parity change", "rank", step % 2 == 1),
        seq("one higher", "step", "rank", step == 1), seq("two higher", "step", "rank", step == 2),
        seq("three higher", "step", "rank", step == 3),
        seq("within 3", "distance", "rank", abs(step) <= 3),
        seq("more than 3 away", "distance", "rank", abs(step) > 3),
    ]
    return out


class RuleLanguage:
    """All rules, with the features the learner's prior is defined on."""

    def __init__(self, simple: list[Simple]):
        names, parts, tables, seen = [], [], [], set()
        for combo in [(s,) for s in simple] + list(combinations(simple, 2)):
            table = combo[0].accepts if len(combo) == 1 else combo[0].accepts & combo[1].accepts
            key = table.tobytes()
            if not table.any() or key in seen:
                continue
            seen.add(key)
            names.append(" and ".join(s.name for s in combo))
            parts.append(combo)
            tables.append(table)
        self.names = names
        self.parts = parts
        self.accepts = np.array(tables)                       # (H, last, new)
        self.extra_parts = np.array([len(p) - 1 for p in parts])
        self.sequential = np.array([np.mean([s.sequential for s in p]) for p in parts])
        self.suit_based = np.array([np.mean([s.feature == "suit" for s in p]) for p in parts])
        self.log_size = np.log(np.maximum(self.accepts.sum(2), 1))  # (H, last)

    def __len__(self) -> int:
        return len(self.names)

    @property
    def simple(self) -> np.ndarray:
        return self.extra_parts == 0

    def index(self, name: str) -> int:
        return self.names.index(name)

    def consistent(self, run: list[int], rejected: list[int] = ()) -> np.ndarray:
        """Rules that accept every card after the starter `run[0]` and
        refuse each card in `rejected`, offered after `run[-1]`."""
        ok = np.ones(len(self), bool)
        for last, new in zip(run[:-1], run[1:]):
            ok &= self.accepts[:, last, new]
        for c in rejected:
            ok &= ~self.accepts[:, run[-1], c]
        return ok


@lru_cache(maxsize=1)
def language() -> RuleLanguage:
    return RuleLanguage(_simple_rules())

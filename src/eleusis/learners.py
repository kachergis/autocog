"""Rule learners for the Eleusis pilot, and how their biases are estimated.

Prior over rules (log, up to a constant):

    -simplicity * (parts - 1) + sequential * (share of sequential parts)
                              + suit * (share of parts about suit or colour)

Likelihood of an accepted card under a rule that fits: 1 / (number of cards
the rule accepts there) ** narrowness. Rules that contradict the evidence get
zero. `narrowness` = 1 is the size principle; 0 treats all fitting rules alike.

Given the posterior, a learner answers probes in one of two ways:
  average  each answer follows the posterior-weighted vote of all rules
  commit   one rule is drawn per sequence and used for all its probes
Either way an answer flips with probability `error`.

Fitting is a grid over biases and error with a flat prior, so a learner's
estimate is a posterior mean and comes with a credible interval.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.special import logsumexp

from src.eleusis.rules import N_CARDS, RANK, RED, SUIT, RuleLanguage, language

BIASES = ("simplicity", "sequential", "narrowness", "suit")
RANGES = {"simplicity": (0.0, 5.0), "sequential": (-3.0, 3.0), "narrowness": (0.0, 1.0),
          "suit": (-3.0, 3.0)}
MODES = ("average", "commit")


@dataclass(frozen=True)
class Item:
    """One sequence with its probes. Cards are deck indices.

    `run[0]` is the dealt starter; the rest were accepted in order.
    `probes` are offered after `run[-1]`; `new_probes` after `new_starter`,
    the dealt first card of another run under the same rule."""

    run: tuple[int, ...]
    rejected: tuple[int, ...]
    probes: tuple[int, ...]
    new_starter: int
    new_probes: tuple[int, ...]
    label: str = ""

    @property
    def pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """(last card, new card) for every probe, in order."""
        last = [self.run[-1]] * len(self.probes) + [self.new_starter] * len(self.new_probes)
        return np.array(last), np.array(self.probes + self.new_probes)


@dataclass
class Evidence:
    """An item reduced to what a rule learner needs: only the fitting rules."""

    fits: np.ndarray       # indices of rules that fit
    log_size: np.ndarray   # summed log accept-set sizes over accepted cards
    votes: np.ndarray      # (fitting rules, probes), 0/1

    @classmethod
    def of(cls, item: Item, lang: RuleLanguage | None = None) -> "Evidence":
        lang = lang or language()
        fits = np.flatnonzero(lang.consistent(list(item.run), list(item.rejected)))
        last, new = item.pairs
        return cls(fits, lang.log_size[fits][:, list(item.run[:-1])].sum(1),
                   lang.accepts[fits][:, last, new].astype(float))


def posterior(ev: Evidence, biases: np.ndarray, lang: RuleLanguage | None = None) -> np.ndarray:
    """Posterior over `ev.fits`; `biases` is (..., 4) in `BIASES` order."""
    lang = lang or language()
    b = np.asarray(biases, float)
    X = np.stack([-lang.extra_parts[ev.fits], lang.sequential[ev.fits], -ev.log_size,
                  lang.suit_based[ev.fits]])
    lp = b @ X
    return np.exp(lp - logsumexp(lp, axis=-1, keepdims=True))


def answer(ev: Evidence, biases, mode: str, error: float, rng: np.random.Generator,
           n_rules: int | None = None) -> np.ndarray:
    """Simulate one sequence's answers. `n_rules` draws that many rules and
    averages them, so 1 is `commit` and None is `average`."""
    p = posterior(ev, biases)
    if mode == "commit":
        n_rules = 1
    vote = p @ ev.votes if n_rules is None else ev.votes[rng.choice(len(p), n_rules, p=p)].mean(0)
    return (rng.random(vote.shape) < error + (1 - 2 * error) * vote).astype(int)


@dataclass
class Grid:
    """Grid of biases x error rates. Fix a bias by giving it one value."""

    axes: dict[str, tuple[float, ...]] = field(default_factory=lambda: {
        "simplicity": tuple(np.linspace(0, 5, 6)), "sequential": tuple(np.linspace(-3, 3, 9)),
        "narrowness": (0.0, 0.5, 1.0), "suit": tuple(np.linspace(-3, 3, 7))})
    errors: tuple[float, ...] = (0.02, 0.08, 0.15, 0.25)

    @property
    def points(self) -> np.ndarray:
        return np.array(list(product(*(self.axes[b] for b in BIASES))))


class RuleModel:
    """Item-wise log likelihoods of answers on a grid, for one answer mode."""

    def __init__(self, items: list[Item], mode: str, grid: Grid | None = None):
        self.mode, self.grid = mode, grid or Grid()
        self.points = self.grid.points
        self.ev = [Evidence.of(it) for it in items]
        self.post = [posterior(e, self.points) for e in self.ev]

    def loglik(self, answers: list[np.ndarray]) -> np.ndarray:
        """(items, errors, grid points)."""
        out = np.empty((len(self.ev), len(self.grid.errors), len(self.points)))
        for i, (ev, P, y) in enumerate(zip(self.ev, self.post, answers)):
            for e, err in enumerate(self.grid.errors):
                if self.mode == "commit":
                    q = err + (1 - 2 * err) * ev.votes
                    out[i, e] = np.log(P @ np.prod(np.where(y == 1, q, 1 - q), axis=1))
                else:
                    q = err + (1 - 2 * err) * (P @ ev.votes)
                    out[i, e] = np.log(np.where(y == 1, q, 1 - q)).sum(1)
        return out

    def estimate(self, ll: np.ndarray) -> dict[str, tuple[float, float, float]]:
        """Posterior mean and 90% interval per bias, from summed `loglik`."""
        w = np.exp(ll - logsumexp(ll)).reshape(-1, len(self.points)).sum(0)
        out = {}
        for j, b in enumerate(BIASES):
            vals = np.array(self.grid.axes[b])
            mass = np.array([w[np.isclose(self.points[:, j], v)].sum() for v in vals])
            # Each grid value stands for the cell around it, ending half-way
            # to its neighbours, so the interval is not tied to grid values.
            edges = np.concatenate([vals[:1], (vals[1:] + vals[:-1]) / 2, vals[-1:]])
            cdf = np.concatenate([[0.0], np.cumsum(mass)])
            lo, hi = np.interp([0.05, 0.95], cdf, edges)
            out[b] = (float(vals @ mass), float(lo), float(hi))
        return out


class SimilarityModel:
    """A rival with no rules: accept cards that resemble the accepted ones.

    Similarity mixes closeness in rank with shared suit and colour; the
    answer is a logistic function of the mean similarity to the run."""

    def __init__(self, items: list[Item]):
        self.points = np.array(list(product((0, 0.25, 0.5, 0.75, 1), (2, 5, 10, 20),
                                            (0.2, 0.35, 0.5, 0.65, 0.8))))
        self.p = []
        for it in items:
            run, new = np.array(it.run[1:]), it.pairs[1]
            rank = np.exp(-abs(RANK[new][:, None] - RANK[run]) / 3).mean(1)
            look = (0.5 * (SUIT[new][:, None] == SUIT[run]) + 0.5 * (RED[new][:, None] == RED[run])).mean(1)
            w, slope, cut = self.points.T[:, :, None]
            self.p.append(1 / (1 + np.exp(-slope * (w * rank + (1 - w) * look - cut))))

    def loglik(self, answers: list[np.ndarray]) -> np.ndarray:
        out = [np.log(np.where(y == 1, p, 1 - p).clip(1e-9)).sum(1) for p, y in zip(self.p, answers)]
        return np.array(out)[:, None, :]


def held_out(ll: np.ndarray) -> float:
    """Leave-one-sequence-out log score, in nats per sequence.

    `ll` is (items, ...) over a grid with a flat prior: each sequence is
    predicted from the grid posterior given the others."""
    flat = ll.reshape(len(ll), -1)
    total = flat.sum(0)
    return float(np.mean([logsumexp(total) - logsumexp(total - row) for row in flat]))


def base_rate_held_out(answers: list[np.ndarray]) -> float:
    """The same score for a learner who only knows its overall accept rate."""
    out = []
    for i, y in enumerate(answers):
        rest = np.concatenate([a for j, a in enumerate(answers) if j != i])
        p = (rest.sum() + 1) / (len(rest) + 2)
        out.append(np.log(np.where(y == 1, p, 1 - p)).sum())
    return float(np.mean(out))

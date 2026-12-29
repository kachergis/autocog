"""Variants of scripts/xsl/lesion.py."""

import json

import numpy as np

from scripts.xsl.lesion import LEAN, SOURCE, VARIANTS, variants
from src.xsl.corpus import load_corpus
from src.xsl.fitting import evaluate
from src.xsl.theory import XSLTheory


def test_variants_pin_only_declared_parameters():
    parent = XSLTheory(**next(e for e in json.loads(SOURCE.read_text()) if e["label"] == "xsl_09")["theory"])
    for name, theory in variants().items():
        th = XSLTheory(**theory)
        pins = VARIANTS[name][0]
        assert th.learn_source == parent.learn_source
        assert set(th.fixed_parameters) == set(pins)
        assert set(th.free_parameters) == set(parent.free_parameters) - set(pins)


def test_lean_variants_run_on_the_corpus():
    entry = next(e for e in json.loads(SOURCE.read_text()) if e["label"] == "xsl_09")
    conditions = load_corpus()[:3]
    for name, theory in variants().items():
        th = XSLTheory(**theory)
        params = th.full_params({k: v for k, v in entry["fit"]["params"].items() if k not in th.fixed_parameters})
        ev = evaluate(th.learner(), params, conditions, "subject")
        assert np.isfinite(ev.nll), name
    assert LEAN["Mmax"] > 1e6

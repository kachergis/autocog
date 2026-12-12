"""scripts/xsl/lean_model.py computes exactly what xsl_09 does at the lean pins."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.xsl.lean_model import learn
from src.xsl.corpus import load_corpus

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ROOT / "results/xsl/lesion_xsl_09/variants.json"
CV = ROOT / "results/xsl/lesion_xsl_09/cv.json"


@pytest.mark.parametrize("variant,exclusion", [("lean", True), ("lean-excl", False)])
def test_matches_xsl_09_at_the_lean_pins(variant, exclusion):
    v = json.loads(VARIANTS.read_text())[variant]
    ns = {"np": np}
    exec(v["learn_source"], ns)
    ref = ns["learn"]
    pins = {k: x for k, x in v["parameters"].items() if not isinstance(x, str)}
    corpus = load_corpus(subjects=False)
    for fold in json.loads(CV.read_text())[variant]["fold_params"]:
        params = {**fold, **pins}
        for c in corpus[::4]:
            trials = c.positional_trials
            a = ref(params, trials, len(c.words), len(c.objects))
            b = learn(params, trials, len(c.words), len(c.objects), exclusion=exclusion)
            np.testing.assert_allclose(b, a, rtol=1e-6, atol=1e-9)

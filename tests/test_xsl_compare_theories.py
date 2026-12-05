"""Helpers of scripts/xsl/compare_theories.py."""

import json

import numpy as np

from scripts.xsl.compare_theories import (
    PARENTS,
    cold_grouped,
    distance_matrix,
    experiment_profiles,
    load_entries,
    rms_by_block,
)


def test_rms_weights_blocks_equally():
    a = [np.zeros(1), np.zeros(9)]
    b = [np.ones(1), np.zeros(9)]
    # per-item pooling would give sqrt(1/10); per-block weighting gives sqrt(1/2)
    assert np.isclose(rms_by_block(a, b), np.sqrt(0.5))


def test_distance_matrix_symmetric_zero_diagonal():
    blocks = [[np.array([0.1, 0.2])], [np.array([0.3, 0.2])], [np.array([0.1, 0.5])]]
    D = distance_matrix(blocks)
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)
    assert np.isclose(D[0, 1], np.sqrt(0.02))


def test_experiment_profiles():
    # 3 theories x 2 experiments
    per_theory = [[np.array([0.0, 0.0]), np.array([0.5])],
                  [np.array([0.2, 0.0]), np.array([0.5])],
                  [np.array([0.0, 0.4]), np.array([0.0])]]
    prof = experiment_profiles(per_theory)
    assert prof.shape == (2, 3)  # pairs (0,1), (0,2), (1,2)
    assert np.allclose(prof[0], [0.1, 0.2, 0.3])
    assert np.allclose(prof[1], [0.0, 0.5, 0.5])


def test_cold_grouped_reads_both_formats(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"x": {"warm": {"heldout_nll": 1.0}, "grouped": {"heldout_nll": 2.0}}}))
    b = tmp_path / "b.json"
    b.write_text(json.dumps([{"label": "y", "scheme": "cold-grouped", "heldout_nll": 3.0},
                             {"label": "z", "scheme": "warm-random", "heldout_nll": 4.0}]))
    assert cold_grouped([a, b, tmp_path / "missing.json"]) == {"x": 2.0, "y": 3.0}


def test_lineage_is_a_tree_rooted_in_kachergis():
    for child in PARENTS:
        seen, node = set(), child
        while node in PARENTS:
            assert node not in seen
            seen.add(node)
            node = PARENTS[node]
        assert node == "kachergis"


def test_load_entries_replaces_and_adds(tmp_path):
    lb, rep, add = (tmp_path / f for f in ("lb.json", "rep.json", "add.json"))
    lb.write_text(json.dumps([{"label": "a", "v": 1}, {"label": "b", "v": 1}]))
    rep.write_text(json.dumps([{"label": "b", "v": 2}, {"label": "c", "v": 2}]))
    add.write_text(json.dumps([{"label": "a", "v": 3}, {"label": "d", "v": 3}]))
    got = {e["label"]: e["v"] for e in load_entries(lb, [rep], [add])}
    assert got == {"a": 1, "b": 2, "d": 3}  # replace only overrides, add only adds

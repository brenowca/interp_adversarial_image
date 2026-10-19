"""Contract for the P7 gate (JOURNAL_V3 §8b): seed gap with unmatched exclusion, the
E1 multiseed verdict rule (population std, bar 0.05), and the A–D branch mapping."""
import importlib.util
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "experiments/2026-10-19_apgd-p7/p7_gate.py"
_spec = importlib.util.spec_from_file_location("p7_gate", _P)
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)


def test_gap_uses_max_over_matched_only():
    aucs = {"noise": 0.90, "blur": 0.99, "jpeg": 0.80}
    r = g.seed_gap(0.95, aucs, {"noise": True, "blur": False, "jpeg": True})
    assert r["gap"] == pytest.approx(0.05)
    assert r["max_benign_family"] == "noise"
    assert r["unmatched"] == ["blur"]


def test_gap_raises_without_matched_family():
    with pytest.raises(ValueError):
        g.seed_gap(0.9, {"noise": 0.5}, {"noise": False})


def test_h2_reported_flag():
    assert g.seed_gap(0.95, {"n": 0.6}, {"n": True})["h2_pass"] is True
    assert g.seed_gap(0.95, {"n": 0.75}, {"n": True})["h2_pass"] is False


def test_verdict_uses_population_std():
    v = g.verdict([0.0, 0.02])            # mean 0.01, pop std 0.01 → 0.03 < 0.05
    assert v["gap_std"] == pytest.approx(0.01)
    assert v["verdict"] == "no-premium"


@pytest.mark.parametrize("gaps,expected", [
    ([-0.06, -0.065, -0.06], "no-premium"),
    ([0.20, 0.21, 0.19], "premium"),
    ([0.05, 0.05, 0.05], "ambiguous"),   # boundary is strict on both sides
    ([0.0, 0.1], "ambiguous"),
])
def test_verdict_rule(gaps, expected):
    assert g.verdict(gaps)["verdict"] == expected


def _cells(l2x, l2z, dxx, dxz):
    return {("L2", "x"): l2x, ("L2", "z"): l2z, ("dx", "x"): dxx, ("dx", "z"): dxz}


@pytest.mark.parametrize("cells,expected", [
    (_cells("no-premium", "no-premium", "no-premium", "no-premium"), "A"),
    (_cells("premium", "premium", "no-premium", "no-premium"), "B"),
    (_cells("no-premium", "no-premium", "premium", "no-premium"), "C"),
    (_cells("premium", "premium", "no-premium", "premium"), "C"),
    (_cells("premium", "ambiguous", "no-premium", "no-premium"), "D"),
    (_cells("no-premium", "no-premium", "ambiguous", "no-premium"), "D"),
])
def test_branch(cells, expected):
    assert g.branch(cells) == expected


def test_branch_requires_all_cells():
    with pytest.raises(ValueError):
        g.branch({("L2", "x"): "premium"})

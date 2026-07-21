"""Contract for Unit F — score↔displacement collapse test (analysis/collapse_test.py).

EXPERIMENT_PLAN_ATTACKS.md E5 (the title figure). NOT a correlation test: "score rises
with ‖Δx‖" is tautological. The informative object is COLLAPSE — do benign and
adversarial examples of equal ‖Δx‖ get the same score? Fit score ~ f(‖Δx‖) (monotone/
spline); test whether family identity adds explanatory power over the residuals. No added
power ⇒ collapse ⇒ thesis demonstrated at the mechanism level.
"""
import numpy as np

from adv_interp.analysis.collapse_test import collapse_test


def _data(sep, n=400, seed=0):
    rng = np.random.RandomState(seed)
    dx = rng.uniform(0.0, 3.0, size=2 * n)
    family = np.array(["benign"] * n + ["adv"] * n)
    score = 2.0 * dx + 0.1 * rng.randn(2 * n)          # score is a function of ‖Δx‖...
    score += sep * (family == "adv")                    # ...plus a family offset iff sep>0
    return dx, score, family


def test_collapse_when_family_blind():
    dx, score, family = _data(sep=0.0)
    out = collapse_test(dx, score, family)
    assert set(out) >= {"family_adds_power", "p_value"}
    assert out["family_adds_power"] is False            # one curve, family adds nothing
    assert out["p_value"] > 0.05


def test_family_adds_power_when_separated():
    dx, score, family = _data(sep=1.5)
    out = collapse_test(dx, score, family)
    assert out["family_adds_power"] is True             # families separate beyond ‖Δx‖
    assert out["p_value"] < 0.05

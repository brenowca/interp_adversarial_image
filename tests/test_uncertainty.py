"""Contract for Unit C — statistical package (detection/uncertainty.py).

Honest variance for a negative-result paper (EXPERIMENT_PLAN_ATTACKS.md E4): a CI for
the gap itself via paired bootstrap over SOURCE IMAGES, and a label-permutation null
that locates observed AUCs against a true chance distribution.
"""
import numpy as np

from adv_interp.detection.uncertainty import (
    bootstrap_auc_ci,
    label_permutation_null,
    paired_gap_ci,
)


def _task(n=150, D=10, shift=1.2, seed=1):
    rng = np.random.RandomState(seed)
    X = np.concatenate([rng.randn(n, D), rng.randn(n, D) + shift])
    y = np.concatenate([np.zeros(n), np.ones(n)])
    groups = np.concatenate([np.arange(n), np.arange(n)])
    return X, y, groups


def test_bootstrap_ci_brackets_auc():
    X, y, groups = _task()
    score = X[:, 0]                              # dim 0 carries the shift → discriminative
    out = bootstrap_auc_ci(y, score, groups, n_boot=400, ci=0.95, seed=0)
    assert set(out) >= {"auc", "lo", "hi"}
    assert out["lo"] <= out["auc"] <= out["hi"]
    assert out["auc"] > 0.8 and out["lo"] > 0.5   # separable → CI well above chance


def test_paired_gap_ci_positive_when_a_more_separable():
    Xa, y, groups = _task(shift=2.0, seed=1)     # task A (fgsm-like): strong
    Xb, _, _ = _task(shift=0.6, seed=2)          # task B (benign-like): weak, same groups
    out = paired_gap_ci(y, Xa[:, 0], y, Xb[:, 0], groups, n_boot=400, ci=0.95, seed=0)
    assert set(out) >= {"gap", "lo", "hi"}
    assert out["gap"] > 0 and out["lo"] > 0       # gap CI excludes zero


def test_label_permutation_null_centered_at_chance():
    X, y, groups = _task()
    out = label_permutation_null(X, y, groups, n_perm=100, n_splits=5, seed=0)
    assert set(out) >= {"auc_observed", "null_mean", "null_std", "p_value"}
    assert out["auc_observed"] > 0.8
    assert abs(out["null_mean"] - 0.5) < 0.08     # permuted labels → chance
    assert out["p_value"] < 0.05

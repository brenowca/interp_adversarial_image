"""Contract for Unit C — success-conditioned AUC (analysis/success_conditioning.py).

EXPERIMENT_PLAN_ATTACKS.md E3: detection AUC computed separately on {successful,
unsuccessful} adversarial subsets at a given ε, with n-per-subset reported and a
`powered` flag (the comparison only has power where both subsets coexist with adequate n).
If success vs failure are equally detectable, the magnitude reading wins directly.
"""
import numpy as np

from adv_interp.analysis.success_conditioning import success_conditioned_auc


def test_subset_aucs_counts_and_powered_flag():
    rng = np.random.RandomState(0)
    nc, ns, nf = 200, 120, 90
    # clean low scores; both perturbed subsets shifted up (both detectable here).
    # shift 2.5 (not 2.0): at 2.0 this RandomState(0) draw gives the fail block sample
    # mean 1.80 → AUC 0.887, below the intended "both strongly detectable" (>0.9).
    score = np.concatenate([rng.randn(nc), rng.randn(ns) + 2.5, rng.randn(nf) + 2.5])
    y = np.concatenate([np.zeros(nc), np.ones(ns), np.ones(nf)])
    flipped = np.concatenate([                       # only defined for perturbed rows
        np.zeros(nc, bool), np.ones(ns, bool), np.zeros(nf, bool)])
    out = success_conditioned_auc(score, y, flipped, min_n=30)
    for k in ("auc_success", "n_success", "auc_fail", "n_fail", "powered"):
        assert k in out
    assert out["n_success"] == ns and out["n_fail"] == nf
    assert out["auc_success"] > 0.9 and out["auc_fail"] > 0.9   # both detectable
    assert out["powered"] is True


def test_unpowered_when_a_subset_too_small():
    rng = np.random.RandomState(1)
    score = np.concatenate([rng.randn(100), rng.randn(100) + 2, rng.randn(3) + 2])
    y = np.concatenate([np.zeros(100), np.ones(100), np.ones(3)])
    flipped = np.concatenate([np.zeros(100, bool), np.ones(100, bool), np.zeros(3, bool)])
    out = success_conditioned_auc(score, y, flipped, min_n=30)
    assert out["powered"] is False                    # n_fail=3 < min_n

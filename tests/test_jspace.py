"""Contract for Unit E — Jacobian j-space decomposition (analysis/jspace.py).

EXPERIMENT_PLAN_ATTACKS.md E12: split Δx into the row-space of J = ∂logits/∂x (the
≤C−1-dim "functional" subspace that actually moves the classifier) and its orthogonal
complement. Thesis: the attack lives in Δx∥ but the detector reads Δx⊥ — it is blind to
the direction that constitutes the attack. Projection-ablation is the test.
"""
import numpy as np

from adv_interp.analysis.jspace import decompose, projection_ablation


def test_decompose_reconstructs_and_is_orthogonal():
    rng = np.random.RandomState(0)
    D, C, N = 20, 3, 50
    J = rng.randn(C, D)                       # ∂logits/∂x, C classes × D dims
    dx = rng.randn(N, D)
    dx_par, dx_perp = decompose(dx, J)
    np.testing.assert_allclose(dx_par + dx_perp, dx, atol=1e-8)      # exact split
    assert np.allclose(J @ dx_perp.T, 0.0, atol=1e-6)               # ⊥ ⟂ row-space(J)
    assert np.all(np.linalg.norm(dx_par, axis=1) <= np.linalg.norm(dx, axis=1) + 1e-8)


def test_projection_ablation_localizes_signal_in_perp():
    rng = np.random.RandomState(0)
    D, C, n = 20, 3, 200
    J = np.eye(D)[:C]                          # row-space = dims 0..2
    base = rng.randn(2 * n, D)
    base[n:, 10] += 2.0                        # class signal in dim 10 → an ORTHOGONAL dim
    y = np.concatenate([np.zeros(n), np.ones(n)])
    groups = np.concatenate([np.arange(n), np.arange(n)])
    out = projection_ablation(base, y, groups, J, n_splits=5)
    for k in ("auc_full", "auc_perp", "auc_par"):
        assert k in out
    assert out["auc_perp"] > 0.9                          # signal is in Δx⊥
    assert out["auc_par"] < 0.6                            # Δx∥ ≈ chance
    assert abs(out["auc_perp"] - out["auc_full"]) < 0.1    # ⊥ recovers the full signal

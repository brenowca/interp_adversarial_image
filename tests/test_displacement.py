"""Contract for Unit A — activation-space displacement (analysis/displacement.py).

‖Δx‖ = || mean_tok(perturbed_activation) − mean_tok(clean_activation) ||_2, per source
image. This is THE axis the attack plan is about (EXPERIMENT_PLAN_ATTACKS.md §0).
"""
import numpy as np
import torch

from adv_interp.analysis.displacement import mean_pool_displacement


def test_known_shift_matches_analytic_norm():
    N, T, D = 16, 197, 768
    clean = torch.zeros(N, T, D)
    pert = clean + 0.1  # every token shifted by +0.1 in every dim
    out = mean_pool_displacement(clean, pert)
    assert set(out) >= {"dx_norm", "x_clean_norm"}
    dx = np.asarray(out["dx_norm"])
    assert dx.shape == (N,)
    # mean over tokens of a constant 0.1 shift is a 0.1 vector in D dims → norm 0.1*sqrt(D)
    np.testing.assert_allclose(dx, 0.1 * np.sqrt(D), rtol=1e-4)
    np.testing.assert_allclose(np.asarray(out["x_clean_norm"]), 0.0, atol=1e-6)


def test_paired_per_image_not_averaged_across_images():
    N, T, D = 8, 10, 4
    clean = torch.zeros(N, T, D)
    pert = clean.clone()
    pert[3] += 1.0  # only image 3 moves
    dx = np.asarray(mean_pool_displacement(clean, pert)["dx_norm"])
    assert dx[3] > 0 and np.allclose(np.delete(dx, 3), 0.0)  # displacement is per-image

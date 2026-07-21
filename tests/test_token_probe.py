"""Contract for Unit D — token-resolved probe (analysis/token_probe.py).

EXPERIMENT_PLAN_ATTACKS.md E9: mean-pooling can erase a LOCALIZED perturbation (stego's
watermark) by construction. Probe without mean-pool — CLS token, max-over-tokens,
per-token — to test whether stego's chance-level AUC is real or a pooling artifact.
"""
import numpy as np
import torch

from adv_interp.analysis.token_probe import token_features


def test_modes_return_per_image_vectors():
    N, T, D = 8, 12, 5
    acts = torch.randn(N, T, D)
    for mode in ("meanpool", "cls", "maxpool"):
        f = np.asarray(token_features(acts, mode))
        assert f.shape == (N, D), f"{mode} → {f.shape}"
    # CLS is exactly token 0
    np.testing.assert_allclose(np.asarray(token_features(acts, "cls")), acts[:, 0].numpy())


def test_maxpool_sees_localized_perturbation_meanpool_washes_it_out():
    torch.manual_seed(0)
    N, T, D = 64, 20, 8
    clean = torch.randn(N, T, D)
    pert = clean.clone()
    pert[:, 7, :] += 3.0                       # perturb ONE token (localized, like a watermark)
    d_mean = (token_features(pert, "meanpool") - token_features(clean, "meanpool")).norm(dim=1)
    d_max = (token_features(pert, "maxpool") - token_features(clean, "maxpool")).norm(dim=1)
    # a 1/T-diluted mean shift is much smaller than the max-over-tokens shift
    assert d_max.mean() > 3 * d_mean.mean()

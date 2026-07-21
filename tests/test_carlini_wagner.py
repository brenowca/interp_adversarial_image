"""Contract for Unit B — minimal-norm attack (attacks/carlini_wagner.py).

CW-L2 (via torchattacks) is the *successful* low-input-norm adversarial anchor that
replaces stego in the design matrix (EXPERIMENT_PLAN_ATTACKS.md E7). Contract: same
call shape as fgsm_attack/pgd_attack — takes NORMALIZED images + a model consuming
normalized inputs, returns NORMALIZED adversarial images; internally operates in [0,1].
Agent B must add `torchattacks` to the env (it is on PyPI).
"""
import torch
import torch.nn as nn

from adv_interp.attacks.carlini_wagner import cw_attack


class _ToyNet(nn.Module):
    """Linear classifier on a normalized 3x8x8 image → 4 classes."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3 * 8 * 8, 4)

    def forward(self, x):
        return self.fc(x.flatten(1))


def test_cw_flips_toy_classifier_and_preserves_space():
    torch.manual_seed(0)
    model = _ToyNet().eval()
    x = torch.randn(24, 3, 8, 8)                # normalized-space inputs
    labels = model(x).argmax(1)                 # start from the model's own predictions
    adv = cw_attack(model, x, labels, steps=50, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    assert adv.shape == x.shape                  # same normalized space, same shape
    acc_after = (model(adv).argmax(1) == labels).float().mean().item()
    assert acc_after < 0.3                        # CW is a strong attack → flips most labels
    # denormalized adversarial must be a valid image in [0,1] (CW works in pixel space)
    denorm = adv * torch.tensor(0.5).view(1, 1, 1, 1) + 0.5
    assert denorm.min() >= -1e-3 and denorm.max() <= 1 + 1e-3

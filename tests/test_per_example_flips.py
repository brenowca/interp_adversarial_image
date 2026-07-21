"""Contract for E3's missing piece — per_example_flips (analysis/success_conditioning.py).

Produces the per-image `flipped` boolean that success_conditioned_auc consumes: True where
the model was correct on the clean image AND wrong on the attacked image (the attack flipped
this example). Derived by comparing per-row argmax — the un-reduced form of
compute_asr._accuracy_on_batches.
"""
import numpy as np
import torch
import torch.nn as nn

from adv_interp.analysis.success_conditioning import per_example_flips


class _ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        return self.fc(x)


def test_flips_are_clean_correct_and_attack_wrong():
    torch.manual_seed(0)
    model = _ToyNet().eval()
    x = torch.randn(20, 4)
    labels = model(x).argmax(1)                 # clean predictions == labels (clean all correct)
    adv = x.clone()
    adv[:8] += 50.0                             # push first 8 far → their argmax changes (flip)
    flipped = np.asarray(per_example_flips(model, x, adv, labels))
    assert flipped.dtype == bool and flipped.shape == (20,)
    # exactly the examples the model now gets wrong (and was right on clean) count as flipped
    with torch.no_grad():
        adv_wrong = (model(adv).argmax(1) != labels).numpy()
    np.testing.assert_array_equal(flipped, adv_wrong)     # the exact contract (clean all-correct)
    assert flipped[:8].sum() >= 3                          # the shoved ones flip (some, not all)
    assert flipped[8:].sum() == 0                          # untouched ones do not

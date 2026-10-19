"""Contract for apgd_ce_attack (attacks/apgd.py), JOURNAL_V3 P7.

Same contract as pgd_attack: normalized in / normalized out, ε-ball and [0,1] clamp in
pixel space. Plus the APGD-specific properties: AutoAttack's checkpoint schedule, the
per-image best-loss output (never worse than the random start, never the clean image),
determinism under a fixed seed, and strength ≥ PGD at equal budget.
"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from adv_interp.attacks.apgd import _checkpoints, apgd_ce_attack
from adv_interp.attacks.pgd import pgd_attack

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
EPS = 0.004


class _ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 32), nn.ReLU(), nn.Linear(32, 10))

    def forward(self, x):
        return self.net(x)


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model = _ToyNet().eval()
    x01 = torch.rand(16, 3, 8, 8)
    x01[0] = 0.0  # pixels on the [0,1] boundary exercise the clamp
    x01[1] = 1.0
    xn = (x01 - MEAN) / STD
    y = model(xn).argmax(1)
    return model, x01, xn, y


def _ce(model, xn, y):
    with torch.no_grad():
        return F.cross_entropy(model(xn), y, reduction="none")


def test_checkpoints_match_autoattack_schedule():
    # AutoAttack apgd: n_iter_2=22, then k -= 3 down to a floor of 6.
    assert _checkpoints(100) == [22, 41, 57, 70, 80, 87, 93, 99]


def test_linf_ball_and_pixel_range(setup):
    model, x01, xn, y = setup
    adv01 = apgd_ce_attack(model, xn, y, epsilon=EPS, n_iter=20) * STD + MEAN
    assert (adv01 - x01).abs().max() <= EPS + 1e-6
    assert adv01.min() >= -1e-6 and adv01.max() <= 1 + 1e-6


def test_every_image_is_perturbed(setup):
    model, x01, xn, y = setup
    adv = apgd_ce_attack(model, xn, y, epsilon=EPS, n_iter=20)
    assert ((adv - xn).flatten(1).abs().amax(1) > 0).all()


def test_deterministic_under_seed(setup):
    model, _, xn, y = setup
    torch.manual_seed(7)
    a = apgd_ce_attack(model, xn, y, epsilon=EPS, n_iter=20)
    torch.manual_seed(7)
    b = apgd_ce_attack(model, xn, y, epsilon=EPS, n_iter=20)
    assert torch.equal(a, b)


def test_increases_loss_and_beats_pgd(setup):
    model, _, xn, y = setup
    clean = _ce(model, xn, y)
    torch.manual_seed(1)
    apgd = _ce(model, apgd_ce_attack(model, xn, y, epsilon=EPS, n_iter=100), y)
    torch.manual_seed(1)
    pgd = _ce(model, pgd_attack(model, xn, y, epsilon=EPS, steps=100, step_size=EPS / 4), y)
    assert (apgd >= clean - 1e-6).all()
    assert apgd.mean() >= pgd.mean() - 1e-4


def test_restarts_never_hurt(setup):
    model, _, xn, y = setup
    torch.manual_seed(3)
    one = _ce(model, apgd_ce_attack(model, xn, y, epsilon=EPS, n_iter=20, n_restarts=1), y)
    torch.manual_seed(3)
    three = _ce(model, apgd_ce_attack(model, xn, y, epsilon=EPS, n_iter=20, n_restarts=3), y)
    # restart 1 of the 3-restart run is identical to the 1-restart run (same RNG stream)
    assert (three >= one - 1e-6).all()


def test_close_to_torchattacks_reference(setup):
    ta = pytest.importorskip("torchattacks")
    model, x01, xn, y = setup

    class _PixelModel(nn.Module):
        def forward(self, z):
            return model((z - MEAN) / STD)

    ref = ta.APGD(_PixelModel().eval(), norm="Linf", eps=EPS, steps=100, n_restarts=1,
                  loss="ce", seed=0)
    ref_adv01 = ref(x01, y)
    torch.manual_seed(0)
    ours = _ce(model, apgd_ce_attack(model, xn, y, epsilon=EPS, n_iter=100), y)
    theirs = _ce(model, (ref_adv01 - MEAN) / STD, y)
    # torchattacks returns the clean image for unbroken samples on some versions and the
    # random-start RNG differs; compare only aggregate strength.
    assert ours.mean() >= 0.95 * theirs.mean()

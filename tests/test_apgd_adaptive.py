"""Contract for the P8 adaptive attack (attacks/apgd.py `apgd_attack` + attacks/adaptive.py
`ProbeObjective`), on a toy token model. No real data.

1. Detector term zero and no success rule ⇒ identical to `apgd_ce_attack` (bit-exact).
2. The probe score inside the attack equals the offline pipeline (mean-pool → standardize
   → logistic), for x and for z (SAE latents per token, then mean-pool).
3. Gradients reach the input through the hook (detach=False) and match finite differences.
4. Success-based output: images that ever succeed return a succeeding iterate.
5. λ > 0 lowers the probe score relative to λ = 0; L∞ ≤ ε and [0,1] hold.
6. The default hook still detaches (collection pipelines unchanged).
"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from adv_interp.attacks.adaptive import ProbeObjective
from adv_interp.attacks.apgd import apgd_attack, apgd_ce_attack
from adv_interp.models.hooks import register_activation_hooks
from adv_interp.sae.autoencoder import SparseAutoencoder

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
EPS = 0.03
LAYER = "blk.mlp"


class _Blk(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(48, 16), nn.GELU(), nn.Linear(16, 16))


class _TokenNet(nn.Module):
    """(B,3,8,8) → 4 tokens of 48 → blk.mlp (B,4,16) → mean → head (10)."""

    def __init__(self):
        super().__init__()
        self.blk = _Blk()
        self.head = nn.Linear(16, 10)

    def forward(self, x):
        b = x.shape[0]
        tok = x.reshape(b, 3, 2, 4, 2, 4).permute(0, 2, 4, 1, 3, 5).reshape(b, 4, 48)
        return self.head(self.blk.mlp(tok).mean(1))


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model = _TokenNet().eval()
    x01 = torch.rand(12, 3, 8, 8)
    xn = (x01 - MEAN) / STD
    y = model(xn).argmax(1)
    return model, x01, xn, y


def _probe(model, xn, sae=None, lam=1.0, tau=0.0, seed=1):
    g = torch.Generator().manual_seed(seed)
    dim = 16 if sae is None else sae.encoder.out_features
    return ProbeObjective(model, LAYER, weight=torch.randn(dim, generator=g), bias=0.1,
                          feat_mean=torch.randn(dim, generator=g) * 0.1,
                          feat_std=torch.rand(dim, generator=g) + 0.5,
                          lam=lam, tau=tau, sae=sae)


def _offline_score(model, xn, obj, sae=None):
    acts, hs = register_activation_hooks(model, [LAYER])
    with torch.no_grad():
        model(xn)
    for h in hs:
        h.remove()
    a = acts[LAYER]
    feats = a.mean(1) if sae is None else F.relu(sae.encoder(a)).mean(1)
    return ((feats - obj.mu) / obj.sd) @ obj.w + obj.b


def test_zero_detector_term_is_apgd_ce(setup):
    model, _, xn, y = setup
    obj = _probe(model, xn, lam=0.0)
    torch.manual_seed(3)
    ref = apgd_ce_attack(model, xn, y, epsilon=EPS, n_iter=30)
    torch.manual_seed(3)
    out = apgd_attack(model, xn, y, epsilon=EPS, n_iter=30,
                      objective=lambda z, lab: (obj(z, lab)[0], None))
    obj.remove()
    assert torch.equal(ref, out)


@pytest.mark.parametrize("use_sae", [False, True])
def test_score_matches_offline_pipeline(setup, use_sae):
    model, _, xn, _ = setup
    sae = SparseAutoencoder(16, 24).eval() if use_sae else None
    obj = _probe(model, xn, sae=sae)
    with torch.no_grad():
        _, s = obj.forward(xn)
    obj.remove()
    torch.testing.assert_close(s, _offline_score(model, xn, obj, sae), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("use_sae", [False, True])
def test_gradient_reaches_input_and_matches_fd(setup, use_sae):
    model, _, xn, y = setup
    model = model.double()
    sae = SparseAutoencoder(16, 24).double().eval() if use_sae else None
    obj = _probe(model, xn, sae=sae, lam=2.0)
    obj.w, obj.mu, obj.sd = obj.w.double(), obj.mu.double(), obj.sd.double()
    z = xn[:2].double().clone().requires_grad_(True)
    loss, _ = obj(z, y[:2])
    (g,) = torch.autograd.grad(loss.sum(), z)
    assert g.abs().sum() > 0
    d = torch.randn_like(z)
    h = 1e-6
    with torch.no_grad():
        fd = (obj(z + h * d, y[:2])[0].sum() - obj(z - h * d, y[:2])[0].sum()) / (2 * h)
    obj.remove()
    assert fd.item() == pytest.approx((g * d).sum().item(), rel=1e-4, abs=1e-6)


def test_success_based_output(setup):
    model, x01, xn, y = setup
    obj = _probe(model, xn, lam=1.0, tau=1e9)   # τ huge ⇒ success = label flipped
    torch.manual_seed(4)
    adv = apgd_attack(model, xn, y, epsilon=0.2, n_iter=30, objective=obj)
    with torch.no_grad():
        logits, s = obj.forward(adv)
    obj.remove()
    assert (logits.argmax(1) != y).float().mean() >= 0.5  # strong budget flips most
    adv01 = adv * STD + MEAN
    assert (adv01 - x01).abs().max() <= 0.2 + 1e-6
    assert adv01.min() >= -1e-6 and adv01.max() <= 1 + 1e-6


def test_success_rule_returns_succeeding_iterate(setup):
    model, _, xn, y = setup
    calls = {"n": 0}
    marks = {}

    def objective(z, lab):
        calls["n"] += 1
        loss = F.cross_entropy(model(z), lab, reduction="none")
        succ = torch.zeros(len(lab), dtype=torch.bool)
        if calls["n"] == 5:                      # only the 5th evaluation "succeeds"
            succ[:] = True
            marks["z"] = z.detach().clone()
        return loss, succ

    torch.manual_seed(6)
    out = apgd_attack(model, xn, y, epsilon=EPS, n_iter=20, objective=objective)
    torch.testing.assert_close(out, marks["z"], rtol=0, atol=1e-6)


def test_lambda_lowers_probe_score(setup):
    model, _, xn, y = setup
    scores = {}
    for lam in (0.0, 10.0):
        obj = _probe(model, xn, lam=lam, tau=-1e9)  # τ unreachable ⇒ max-loss output
        torch.manual_seed(8)
        adv = apgd_attack(model, xn, y, epsilon=EPS, n_iter=50, objective=obj)
        with torch.no_grad():
            scores[lam] = obj.forward(adv)[1].mean().item()
        obj.remove()
    assert scores[10.0] < scores[0.0]


def test_default_hook_still_detaches(setup):
    model, _, xn, _ = setup
    acts, hs = register_activation_hooks(model, [LAYER])
    model(xn.clone().requires_grad_(True))
    for h in hs:
        h.remove()
    assert not acts[LAYER].requires_grad


def test_per_image_probe_parameters(setup):
    """Per-image (B, F) probe parameters score each image with its own probe."""
    model, _, xn, _ = setup
    shared = [_probe(model, xn, seed=s) for s in (1, 2)]
    with torch.no_grad():
        s1, s2 = (o.forward(xn)[1] for o in shared)
    for o in shared:
        o.remove()
    pick = torch.arange(len(xn)) % 2 == 0          # even images → probe 1, odd → probe 2
    stack = lambda a, b: torch.where(pick.view(-1, *([1] * a.dim())), a, b)
    per = ProbeObjective(model, LAYER,
                         weight=stack(shared[0].w, shared[1].w), bias=torch.where(pick, 0.1, 0.1),
                         feat_mean=stack(shared[0].mu, shared[1].mu),
                         feat_std=stack(shared[0].sd, shared[1].sd), lam=1.0, tau=torch.zeros(len(xn)))
    with torch.no_grad():
        s = per.forward(xn)[1]
    per.remove()
    torch.testing.assert_close(s, torch.where(pick, s1, s2), rtol=1e-5, atol=1e-5)


def test_apgd_ce_bit_exact_vs_p7_golden():
    """Regression: apgd_ce_attack reproduces the P7 implementation (SHA 5418fc2) bit for bit
    on a fixed toy model / seed (fixture generated from that SHA)."""
    from pathlib import Path
    g = torch.load(Path(__file__).parent / "fixtures/apgd_ce_p7_golden.pt", weights_only=False)
    m = nn.Sequential(nn.Flatten(), nn.Linear(192, 32), nn.ReLU(), nn.Linear(32, 10)).eval()
    m.load_state_dict(g["model_state"])
    torch.manual_seed(5)
    out = apgd_ce_attack(m, g["x"], g["y"], epsilon=0.03, n_iter=37, n_restarts=2)
    assert torch.equal(out, g["out"])


def test_success_rule_returns_LAST_succeeding_iterate(setup):
    """Two successes at different evaluations: the output is the later one."""
    model, _, xn, y = setup
    calls = {"n": 0}
    marks = {}

    def objective(z, lab):
        calls["n"] += 1
        loss = F.cross_entropy(model(z), lab, reduction="none")
        succ = torch.zeros(len(lab), dtype=torch.bool)
        if calls["n"] in (4, 9):
            succ[:] = True
            marks[calls["n"]] = z.detach().clone()
        return loss, succ

    torch.manual_seed(6)
    out = apgd_attack(model, xn, y, epsilon=EPS, n_iter=20, objective=objective)
    assert not torch.allclose(marks[4], marks[9])
    torch.testing.assert_close(out, marks[9], rtol=0, atol=1e-6)

"""Contract for the minimal-*displacement* CW attack (attacks/cw_min_displacement.py).

This attacker is NOT torchattacks.CW: it minimizes ‖Δh_L‖ (activation displacement at
the probed layer — the thesis variable) subject to misclassification, not the input
L2. The three properties bought here are the ones the experiment's verdict rests on:

(a) a step flagged ``success`` really is a top-1 misclassification;
(b) the realized displacement shrinks monotonically as the attack weight c falls
    (sanity of the outer binary search — the whole "floor" reading depends on it);
(c) every iterate is a valid image in PIXEL [0,1] space (the project's bug nº1 was a
    clamp in NORMALIZED space).

Plus (d): the reported ``dx_returned`` equals a fresh recomputation of the pooled
displacement — the same quantity ``cli/compute_displacement`` measures downstream.
"""
import torch
import torch.nn as nn

from adv_interp.attacks.cw_min_displacement import cw_min_displacement

# mean/std = 0.5 ⇒ normalized = 2·pixel − 1, so the [0,1] box is easy to assert.
MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]


class _ToyBlock(nn.Module):
    """Stands in for `encoder_layer_k.mlp`: emits a (B, T, D) token activation."""

    def __init__(self, tokens: int = 4, dim: int = 6):
        super().__init__()
        self.tokens, self.dim = tokens, dim
        self.fc = nn.Linear(3 * 8 * 8, tokens * dim)

    def forward(self, x):
        return self.fc(x.flatten(1)).view(-1, self.tokens, self.dim)


class _ToyNet(nn.Module):
    """Linear classifier reading the mean-pooled block output — like the real probe."""

    def __init__(self):
        super().__init__()
        self.block = _ToyBlock()
        self.head = nn.Linear(6, 4)

    def forward(self, x):
        return self.head(self.block(x).mean(dim=1))


def _fixture(n: int = 24, seed: int = 0):
    torch.manual_seed(seed)
    model = _ToyNet().eval()
    x01 = torch.rand(n, 3, 8, 8) * 0.6 + 0.2          # safely inside the box
    x = (x01 - 0.5) / 0.5                              # normalized space
    labels = model(x).argmax(1)                        # attack the model's own call
    return model, x, labels


def _pooled(model, x):
    """Mean-pooled block activation — the representation the attack minimizes."""
    with torch.no_grad():
        return model.block(x).mean(dim=1)


def test_success_flag_means_topk_flip_and_dx_is_measured_consistently():
    model, x, labels = _fixture()
    out = cw_min_displacement(
        model, x, labels, target_layer="block", mean=MEAN, std=STD,
        steps=60, binary_search_steps=4, lr=0.05, c_init=4.0,
    )
    assert bool(out["success"].any()), "attack never succeeded on the toy model"

    # (a) success ⟹ top-1 differs from the true label, on the RETURNED image.
    with torch.no_grad():
        preds = model(out["adv"]).argmax(1)
    succ = out["success"]
    assert (preds[succ] != labels[succ]).all()
    # and the floor is only defined where we actually succeeded
    assert torch.isfinite(out["dx_floor"][succ]).all()
    assert torch.isnan(out["dx_floor"][~succ]).all()

    # (d) dx_returned == fresh recomputation of the pooled displacement (the same
    #     quantity cli/compute_displacement measures from collected activations).
    dx_recomputed = (_pooled(model, out["adv"]) - _pooled(model, x)).norm(dim=1)
    assert torch.allclose(out["dx_returned"], dx_recomputed, atol=1e-4, rtol=1e-3)
    # for successful images the returned candidate IS the floor candidate
    assert torch.allclose(out["dx_returned"][succ], out["dx_floor"][succ], atol=1e-4)


def test_displacement_shrinks_monotonically_as_c_falls():
    """Sanity of the outer binary search: lower attack weight ⇒ smaller realized
    ‖Δh‖ among the images that still flip, until the attack stops succeeding."""
    model, x, labels = _fixture()
    c_levels = [8.0, 2.0, 0.5]
    runs = [
        cw_min_displacement(
            model, x, labels, target_layer="block", mean=MEAN, std=STD,
            steps=80, binary_search_steps=1, lr=0.05, c_init=c,
        )
        for c in c_levels
    ]

    always = runs[0]["success"] & runs[1]["success"] & runs[2]["success"]
    assert int(always.sum()) >= 5, "need a common successful subset to compare"

    floors = [r["dx_floor"][always] for r in runs]
    for lo, hi in zip(floors[1:], floors[:-1]):
        # non-increasing with a slack for finite-step optimization noise
        assert (lo <= hi * 1.10 + 1e-4).all()
    # and the effect is real, not just within slack
    assert floors[-1].mean() < floors[0].mean()

    # success can only get harder as c falls
    counts = [int(r["success"].sum()) for r in runs]
    assert counts == sorted(counts, reverse=True)


def test_every_iterate_is_a_valid_pixel_space_image():
    model, x, labels = _fixture()
    out = cw_min_displacement(
        model, x, labels, target_layer="block", mean=MEAN, std=STD,
        steps=40, binary_search_steps=3, lr=0.05, c_init=4.0,
    )
    # (c) the tanh change of variables keeps every candidate inside [0,1] pixels
    adv01 = out["adv01"]
    assert torch.isfinite(adv01).all()
    assert adv01.min() >= 0.0 and adv01.max() <= 1.0
    # the NORMALIZED output is the exact renormalization of that pixel image
    assert torch.allclose(out["adv"], (adv01 - 0.5) / 0.5, atol=1e-6)


def test_trace_records_one_entry_per_binary_search_step():
    model, x, labels = _fixture()
    bss = 3
    out = cw_min_displacement(
        model, x, labels, target_layer="block", mean=MEAN, std=STD,
        steps=20, binary_search_steps=bss, lr=0.05, c_init=4.0,
        record_trace=True,
    )
    assert len(out["trace"]) == bss
    for entry in out["trace"]:
        assert entry["dx"].shape == (x.shape[0],)
        assert entry["success"].dtype == torch.bool
        assert entry["h"].shape == (x.shape[0], 6)
        # dx is defined exactly where that step succeeded
        assert torch.isfinite(entry["dx"][entry["success"]]).all()

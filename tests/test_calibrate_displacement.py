"""Contract for build #4 — matched-‖Δx‖ calibration (scripts/calibrate_benign_l2.py).

The E1/E5 decision: benigns are calibrated so their ACTIVATION displacement ‖Δx‖ matches
FGSM's, not their input-L2 (the smoke showed FGSM ‖Δx‖≈2.0 vs benigns 0.19–0.59 at matched
input-L2). `measure_displacement` measures ‖Δx‖ through a forward; with an identity forward
it must reduce exactly to the input-space L2 (`measure_l2`), and it must be monotonic in the
perturbation param so `bisect` can hit a target.
"""
import importlib.util
import sys
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location(
    "calib", Path(__file__).resolve().parents[1] / "scripts" / "calibrate_benign_l2.py")
calib = importlib.util.module_from_spec(_spec)
sys.modules["calib"] = calib
_spec.loader.exec_module(calib)


def _identity_forward(x):
    """Toy forward: activation = the image as a single token → mean_T is the flattened
    image, so ‖Δx‖ in 'activation space' equals the normalized input-space L2."""
    return x.flatten(1).unsqueeze(1)  # (B, C*H*W) → (B, 1, C*H*W)


def test_displacement_reduces_to_input_l2_under_identity_forward():
    clean = [torch.randn(8, 3, 16, 16) for _ in range(2)]
    cfg = {"sigma": 0.01}
    dx = calib.measure_displacement(clean, "gaussian_noise", cfg, _identity_forward)
    l2 = calib.measure_l2(clean, "gaussian_noise", cfg)
    assert abs(dx - l2) / l2 < 1e-4          # identity forward → ‖Δx‖ == input L2


def test_displacement_monotonic_and_bisectable():
    clean = [torch.randn(8, 3, 16, 16) for _ in range(2)]
    f = lambda p: calib.measure_displacement(clean, "gaussian_noise", {"sigma": p}, _identity_forward)
    assert f(0.02) > f(0.005)                # monotonic in the param
    target = 0.5 * (f(0.005) + f(0.02))
    knob, val = calib.bisect(f, 0.005, 0.02, target, increasing=True, is_int=False)
    assert abs(val - target) / target < 0.05  # bisection converges on the ‖Δx‖ target

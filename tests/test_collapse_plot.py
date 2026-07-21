"""Contract for E5's missing piece — the collapse figure (analysis/collapse_test.py).

plot_collapse renders the title figure: per-example detector score vs ‖Δx‖, colored by
family, with per-family binned-mean curves and the collapse verdict annotated. It writes a
PNG and returns the collapse_test dict.
"""
from pathlib import Path

import numpy as np

from adv_interp.analysis.collapse_test import plot_collapse


def test_plot_writes_png_and_returns_verdict(tmp_path):
    rng = np.random.RandomState(0)
    n = 300
    dx = rng.uniform(0, 3, 2 * n)
    family = np.array(["benign"] * n + ["adv"] * n)
    score = 2.0 * dx + 1.5 * (family == "adv") + 0.1 * rng.randn(2 * n)  # separated → power
    out = tmp_path / "collapse.png"
    res = plot_collapse(dx, score, family, out)
    assert out.exists() and out.stat().st_size > 0          # a figure was written
    assert "family_adds_power" in res and res["family_adds_power"] is True

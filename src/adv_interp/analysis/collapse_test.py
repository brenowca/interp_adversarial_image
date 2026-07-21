"""Unit F — score↔displacement collapse test (EXPERIMENT_PLAN_ATTACKS.md E5).

The title figure's statistic. NOT a correlation test: "detector score rises with ‖Δx‖"
is tautological for a magnitude detector. The informative question is COLLAPSE — do
benign and adversarial examples of equal ‖Δx‖ receive the same score? Fit a flexible
monotone-ish curve score ~ f(‖Δx‖) (reduced model), then a full model that also lets each
family shift; a nested F-test asks whether family identity adds explanatory power over
‖Δx‖ alone. No added power ⇒ one family-blind curve ⇒ thesis demonstrated at the
mechanism level.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _poly_basis(x: np.ndarray, degree: int = 3) -> np.ndarray:
    """Intercept + degree-``degree`` polynomial of standardized ``x`` (a flexible
    smooth fit for score ~ f(‖Δx‖); standardization keeps the Vandermonde conditioned)."""
    z = (x - x.mean()) / (x.std() + 1e-12)
    return np.vstack([z ** k for k in range(degree + 1)]).T  # (n, degree+1)


def _family_dummies(family: np.ndarray) -> np.ndarray:
    """One-hot for family with the first level dropped (avoids collinearity with the
    intercept). Returns (n, n_levels-1); empty (n, 0) if only one family present."""
    levels = sorted(set(map(str, family)))
    fam = np.asarray(list(map(str, family)))
    if len(levels) <= 1:
        return np.zeros((len(fam), 0))
    return np.stack([(fam == lv).astype(float) for lv in levels[1:]], axis=1)


def _rss(X: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(resid @ resid)


def collapse_test(dx_norm, score, family, degree: int = 3, alpha: float = 0.05) -> dict:
    """Nested-model test of whether family adds power over f(‖Δx‖).

    Reduced:  score ~ poly(dx_norm)
    Full:     score ~ poly(dx_norm) + family
    F-test on the added family terms. ``family_adds_power`` is True iff p < alpha
    (families separate beyond displacement — thesis NOT supported). Also returns the
    R² increase from adding family.
    """
    dx = np.asarray(dx_norm, dtype=np.float64)
    y = np.asarray(score, dtype=np.float64)
    family = np.asarray(family)
    n = len(y)

    base = _poly_basis(dx, degree)                 # (n, degree+1), includes intercept
    dummies = _family_dummies(family)              # (n, k)
    k = dummies.shape[1]

    X_reduced = base
    X_full = np.hstack([base, dummies])

    rss_r = _rss(X_reduced, y)
    rss_f = _rss(X_full, y)
    tss = float(((y - y.mean()) ** 2).sum()) + 1e-12
    df_full = X_full.shape[1]

    if k == 0:                                      # only one family → nothing to add
        return {"family_adds_power": False, "p_value": 1.0, "delta_r2": 0.0,
                "f_stat": 0.0, "n": n}

    # Nested F: numerator df = k (added family terms), denominator df = n - df_full.
    df_den = n - df_full
    num = (rss_r - rss_f) / k
    den = rss_f / df_den if df_den > 0 else np.nan
    f_stat = num / den if den and den > 0 else np.inf
    p_value = float(stats.f.sf(f_stat, k, df_den)) if np.isfinite(f_stat) else 0.0
    delta_r2 = (rss_r - rss_f) / tss

    return {
        "family_adds_power": bool(p_value < alpha),
        "p_value": p_value,
        "delta_r2": float(delta_r2),
        "f_stat": float(f_stat),
        "n": n,
    }

#!/usr/bin/env python3
"""P7 gate logic (JOURNAL_V3 §8b, frozen 2026-10-19). Pure functions, no I/O.

gap_s = AUC(clean vs apgd) − max_f AUC(clean vs benign_f) per seed, over the families
that are matched in that arm (``unmatched`` families are reported, never in the max).
Verdict over seeds (population std, E1 multiseed rule):
    no-premium  if mean + 2·std < 0.05
    premium     if mean − 2·std > 0.05
    ambiguous   otherwise
"""
from __future__ import annotations

import numpy as np

BAR = 0.05
H2_GAP, H2_MAX_BENIGN = 0.3, 0.7  # original H2 gate — reported, never decides


def seed_gap(apgd_auc: float, benign_aucs: dict, matched: dict) -> dict:
    """``benign_aucs``/``matched``: family → AUC / bool. Raises if no family is matched."""
    used = {f: a for f, a in benign_aucs.items() if matched.get(f, False)}
    if not used:
        raise ValueError("no matched benign family in this arm/seed")
    fam_max = max(used, key=used.get)
    gap = apgd_auc - used[fam_max]
    return {
        "gap": gap,
        "apgd_auc": apgd_auc,
        "max_benign_auc": used[fam_max],
        "max_benign_family": fam_max,
        "families_in_max": sorted(used),
        "unmatched": sorted(f for f in benign_aucs if f not in used),
        "h2_pass": bool(gap > H2_GAP and used[fam_max] < H2_MAX_BENIGN),
    }


def verdict(gaps) -> dict:
    g = np.asarray(list(gaps), dtype=float)
    if g.size == 0:
        raise ValueError("no seeds")
    m, sd = float(g.mean()), float(g.std(ddof=0))
    if m + 2 * sd < BAR:
        v = "no-premium"
    elif m - 2 * sd > BAR:
        v = "premium"
    else:
        v = "ambiguous"
    return {"n_seeds": int(g.size), "gap_mean": m, "gap_std": sd,
            "mean_plus_2std": m + 2 * sd, "mean_minus_2std": m - 2 * sd, "verdict": v}


def branch(cells: dict) -> str:
    """``cells``: (arm, rep) → verdict, for arms {L2, dx} × reps {x, z}.

    A: no-premium in all 4 · B: premium in both L2 cells, no-premium in both Δx cells ·
    C: premium in any Δx cell · D: anything else.
    """
    need = {(a, r) for a in ("L2", "dx") for r in ("x", "z")}
    if set(cells) != need:
        raise ValueError(f"cells must be exactly {sorted(need)}")
    if any(cells[("dx", r)] == "premium" for r in ("x", "z")):
        return "C"
    if all(v == "no-premium" for v in cells.values()):
        return "A"
    if all(cells[("L2", r)] == "premium" for r in ("x", "z")) and \
       all(cells[("dx", r)] == "no-premium" for r in ("x", "z")):
        return "B"
    return "D"

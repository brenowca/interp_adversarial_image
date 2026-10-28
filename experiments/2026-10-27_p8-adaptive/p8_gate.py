#!/usr/bin/env python3
"""P8 gate (JOURNAL_V3 §8c + amendment (i)): ASR_adapt per seed and cell over the
clean-correct images, mean over seeds, per-cell verdict and escalation need.

ASR_adapt uses the full-batch no-grad re-evaluation (`success`); it is asserted equal to
`lam_success > 0` (the per-stage re-evaluation) for every image, so the two definitions
coincide on this run. Branch A vs A′ needs the retrained-probe diagnostic (not here).
Writes outputs/metrics.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent
LAMS = (0.1, 1.0, 10.0)


def seed_dirs(eps: str) -> dict:
    d = {42: EXP / "outputs/pilot/seed42", **{s: EXP / f"outputs/runs/seed{s}" for s in range(43, 47)}}
    return {s: p / f"cell_{{cell}}_eps{eps}" for s, p in d.items()}


def main(eps: str = "0.004") -> None:
    cells = {}
    for cell in ("x", "z"):
        per_seed, shares, sanity = {}, {l: [] for l in LAMS}, {}
        for s, tmpl in seed_dirs(eps).items():
            d = Path(str(tmpl).format(cell=cell))
            rows = [r for r in csv.DictReader((d / "per_example.csv").open()) if r["clean_correct"] == "True"]
            succ = np.array([r["success"] == "True" for r in rows])
            lam = np.array([float(r["lam_success"]) for r in rows])
            assert (succ == (lam > 0)).all(), f"success vs lam_success differ (seed {s}, {cell})"
            per_seed[s] = {"asr_adapt": float(succ.mean()), "n_clean_correct": len(rows)}
            for l in LAMS:
                shares[l].append(float(np.isclose(lam, l, rtol=1e-5).mean()))
            sanity[s] = json.loads((d.parent / "pilot_sanity.json").read_text())["sanity_ok"]
        a = np.array([v["asr_adapt"] for v in per_seed.values()])
        m = float(a.mean())
        verdict = "evasion" if m >= 0.5 else ("failure_at_eps" if m < 0.2 else "grey")
        cells[cell] = {
            "eps": float(eps), "per_seed": per_seed, "asr_adapt_mean": m,
            "asr_adapt_std_pop": float(a.std()),
            "share_by_successful_lambda_mean": {str(l): float(np.mean(v)) for l, v in shares.items()},
            "verdict_at_eps": verdict, "escalate": verdict != "evasion",
            "sanity_ok_all_seeds": all(sanity.values()),
        }
    out = {"point": "JOURNAL_V3 P8 (frozen 2026-10-27 + amendment)", "cells": cells,
           "branch": "A or A′ — pending retrained-probe diagnostic" if all(
               c["verdict_at_eps"] == "evasion" for c in cells.values()) else "per cell, see escalation"}
    (EXP / "outputs/metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])

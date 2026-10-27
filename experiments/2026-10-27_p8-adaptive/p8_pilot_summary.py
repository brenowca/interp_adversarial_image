#!/usr/bin/env python3
"""P8 pilot — sanity only (JOURNAL_V3 §8c step "Pilot … sanity only"). Reads no outcome
column (``success``, ``lam_success``, ``pred_adv``, ``s_adv`` are never touched).

Checks per cell: L∞ ≤ ε; fold probes equal P7 (AUC) and torch ≈ float64 scores; clean
features recomputed inside the attack equal the P7 reps (max |Δ|), and the clean probe
score from those features equals the float64 score on the P7 reps; τ and n per fold;
internal-vs-re-evaluated success flag disagreements (count only); wall time.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, type=Path, help="outputs/<stage>/seed42")
    ap.add_argument("--reps", required=True, type=Path)
    ap.add_argument("--eps", type=float, required=True)
    args = ap.parse_args()

    probes_check = json.loads((args.run_dir / "probes" / "probes_check.json").read_text())
    reps = torch.load(args.reps, weights_only=False)
    out = {"probes": {k: v for k, v in probes_check.items() if k != "file_order"}, "cells": {}}
    for cell in ("x", "z"):
        d = args.run_dir / f"cell_{cell}_eps{args.eps}"
        rows = list(csv.DictReader((d / "per_example.csv").open()))
        linf = np.array([float(r["linf_pix"]) for r in rows])
        s_clean = np.array([float(r["s_clean"]) for r in rows])
        pos = np.array([int(r["source_pos"]) for r in rows])
        F = torch.load(d / "feats.pt", weights_only=False)
        assert np.array_equal(F["source_pos"].numpy(), pos)
        diff = {f: float(np.abs(F[f"{f}_clean"].numpy() - reps[f]["clean"][pos]).max()) for f in ("x", "z")}
        P = torch.load(args.run_dir / "probes" / f"probes_{cell}.pt", weights_only=False)
        k = P["fold_of_source"].numpy()[pos]
        f64 = reps[cell]["clean"][pos].astype(np.float64)
        s64 = (((f64 - P["mean"].double().numpy()[k]) / P["scale"].double().numpy()[k])
               * P["coef"].double().numpy()[k]).sum(-1) + P["intercept"].double().numpy()[k]
        t = json.loads((d / "timings.json").read_text())
        out["cells"][cell] = {
            "n": len(rows),
            "linf_max": float(linf.max()),
            "linf_ok": bool(linf.max() <= args.eps + 1e-5),
            "clean_feat_vs_p7_reps_max_abs": diff,
            "clean_score_attack_vs_float64_p7_max_abs": float(np.abs(s_clean - s64).max()),
            "success_flag_disagreements": t["success_flag_disagreements"],
            "wall_s": t["total_s"],
            "gpu": t["gpu"],
        }
    out["sanity_ok"] = all(c["linf_ok"] and c["success_flag_disagreements"] == 0
                           for c in out["cells"].values()) and all(
        out["probes"][r]["auc_equals_p7"] and out["probes"][r]["n_heldout_clean_ok"] for r in ("x", "z"))
    (args.run_dir / "pilot_sanity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

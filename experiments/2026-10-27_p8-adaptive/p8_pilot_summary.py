#!/usr/bin/env python3
"""P8 pilot — sanity only (JOURNAL_V3 §8c step "Pilot … sanity only"). Reads no outcome
column (``success``, ``lam_success``, ``pred_adv``, ``s_adv`` are never touched).

Checks per cell: L∞ ≤ ε; fold probes equal P7 (AUC) and torch ≈ float64 scores; clean
features recomputed inside the attack equal the P7 reps (max |Δ|), and the clean probe
score from those features equals the float64 score on the P7 reps; τ and n per fold;
disagreements between the per-stage and the final no-grad re-evaluation of success (count
only; neither is apgd_attack's internal flag); SAE health of the seed at mlp_10 (from the
P7 ``p7_auc.csv``; z cell invalid-SAE otherwise); wall time. ``sanity_ok`` applies fixed
thresholds (written 2026-10-28, from the code review): feature and score differences
< 1e-4, L∞ ≤ ε + 1e-5, 0 disagreements, fold AUC = P7, ≥ 300 held-out clean per fold.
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
    ap.add_argument("--p7-auc", type=Path, default=Path(__file__).resolve().parents[1]
                    / "2026-10-19_apgd-p7/outputs/detect/p7_auc.csv")
    args = ap.parse_args()
    TOL = 1e-4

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
    seed = probes_check["seed"]
    h = next(r for r in csv.DictReader(args.p7_auc.open())
             if int(r["seed"]) == seed and r["layer"] == "mlp_10" and r["rep"] == "z")
    out["sae_mlp_10"] = {"fve": float(h["sae_fve"]), "dead": float(h["sae_dead"]), "ok": h["sae_ok"] == "True"}
    for cell, c in out["cells"].items():
        c["thresholds_ok"] = (max(c["clean_feat_vs_p7_reps_max_abs"].values()) < TOL
                              and c["clean_score_attack_vs_float64_p7_max_abs"] < TOL)
    out["z_cell_valid_sae"] = out["sae_mlp_10"]["ok"]
    out["sanity_ok"] = all(c["linf_ok"] and c["success_flag_disagreements"] == 0 and c["thresholds_ok"]
                           for c in out["cells"].values()) and all(
        out["probes"][r]["auc_equals_p7"] and out["probes"][r]["n_heldout_clean_ok"] for r in ("x", "z")) \
        and out["z_cell_valid_sae"]
    (args.run_dir / "pilot_sanity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

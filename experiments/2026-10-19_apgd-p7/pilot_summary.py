#!/usr/bin/env python3
"""P7 pilot — assemble pilot_metrics.json (outcome-blind; no detector score is read).

Inputs (all from disk, no hardcoded reference numbers):
  * this pilot: inputs_summary.json, displacement.csv (reduce_acts: clean vs apgd, 6 layers)
  * reference FGSM@0.004 input L2: H2-v2 metrics.json → l2_report.fgsm.l2_mean
  * reference ‖Δx‖ target at mlp_10: E1 calib/dx_calibration.json → fgsm_target_dx
  * E1 seed-42 per-layer ‖Δx‖ of FGSM + dx-matched benigns: P1 runs/seed42/displacement.csv

Applies the decision rule written in README.md BEFORE the run: per arm, if APGD's mean
is within ±20% of the existing target, the arm reuses the existing benigns (H2-v2 for L2,
E1 for Δx); otherwise it recalibrates to APGD's measured mean.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TOL = 0.20


def load_disp(path: Path):
    d = defaultdict(lambda: defaultdict(dict))  # fam -> layer -> source_idx -> (dx, xcn, label)
    for r in csv.DictReader(path.open()):
        d[r["family"]][r["layer"]][int(r["source_idx"])] = (
            float(r["dx_norm"]), float(r["x_clean_norm"]), int(r["label"]))
    return d


def rule(measured: float, target: float) -> dict:
    ratio = measured / target
    within = abs(ratio - 1) <= TOL
    return {"measured_mean": measured, "existing_target": target, "ratio": ratio,
            "within_tol": within, "decision": "reuse_existing_benigns" if within else "recalibrate_to_apgd"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot-dir", required=True)
    ap.add_argument("--h2v2-metrics", required=True)
    ap.add_argument("--e1-calib", required=True)
    ap.add_argument("--e1-seed42-disp", required=True)
    ap.add_argument("--timings", required=True)
    args = ap.parse_args()

    pdir = Path(args.pilot_dir)
    inputs = json.loads((pdir / "inputs_summary.json").read_text())
    reduce_meta = json.loads((pdir / "reduce_meta.json").read_text())
    ours = load_disp(pdir / "displacement.csv")["apgd"]
    ref = load_disp(Path(args.e1_seed42_disp))
    l2_ref = json.loads(Path(args.h2v2_metrics).read_text())["l2_report"]["fgsm"]["l2_mean"]
    dx_ref = json.loads(Path(args.e1_calib).read_text())["fgsm_target_dx"]

    layers = sorted(ours, key=lambda L: int(L.split("_")[1]))
    per_layer, clean_check = {}, {}
    for L in layers:
        idx = sorted(ours[L])
        dx = np.array([ours[L][i][0] for i in idx])
        row = {"apgd_dx_mean": float(dx.mean()), "apgd_dx_std": float(dx.std()),
               "apgd_dx_q25": float(np.quantile(dx, 0.25)), "apgd_dx_q75": float(np.quantile(dx, 0.75))}
        for fam, layers_ref in ref.items():
            v = np.array([t[0] for t in layers_ref[L].values()])
            row[f"e1s42_{fam}_dx_mean"] = float(v.mean())
        per_layer[L] = row
        # Same source images as E1 seed 42? Same sorted-glob order on both sides → compare
        # label vectors and clean-activation norms row by row (rule 6: labels are the key).
        r42 = ref["fgsm"][L]
        lab_ok = all(ours[L][i][2] == r42[i][2] for i in idx) and len(idx) == len(r42)
        xcn_diff = max(abs(ours[L][i][1] - r42[i][1]) for i in idx)
        clean_check[L] = {"labels_equal": lab_ok, "x_clean_norm_max_abs_diff": xcn_diff}

    metrics = {
        "exploratory": False,
        "outcome_blind": True,
        "note": "No detector was fit or read. Pilot feeds the P7 matching decision only.",
        "inputs": inputs,
        "reduce_label_alignment_ok": reduce_meta["label_alignment_ok"],
        "same_sources_as_e1_seed42": clean_check,
        "arm_L2": rule(inputs["l2_norm_mean"], l2_ref),
        "arm_dx": rule(per_layer["mlp_10"]["apgd_dx_mean"], dx_ref),
        "per_layer_dx": per_layer,
        "timings_s": json.loads(Path(args.timings).read_text()),
        "sources": {"h2v2_metrics": args.h2v2_metrics, "e1_calib": args.e1_calib,
                    "e1_seed42_disp": args.e1_seed42_disp},
    }
    (pdir / "pilot_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("inputs", "arm_L2", "arm_dx", "same_sources_as_e1_seed42")}, indent=2))


if __name__ == "__main__":
    main()

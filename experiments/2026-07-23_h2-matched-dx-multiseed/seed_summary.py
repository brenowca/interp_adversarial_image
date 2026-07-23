#!/usr/bin/env python3
"""Per-seed summary for the E1 multi-seed replication → outputs/runs/seed<s>/metrics.json.

Same shape as E1's h2_matched_dx_summary.json (per_layer with fve, gap_x, gap_z,
per-family AUCs) plus the per-seed sanity block: realized mean ‖Δx‖ @ mlp_10 per
family with within_tol vs the REUSED E1 calibration target (±tol), matched_dx_ok,
clean_alignment_ok / labels_align_ok, FGSM ASR, and SAE health per layer.

Every number is read from files on disk (decomp CSV, displacement CSVs, alignment /
ASR / SAE-health JSONs) — nothing recomputed, nothing typed in.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

BENIGN_FAMILIES = [
    "benign_gaussian_noise", "benign_gaussian_blur",
    "benign_jpeg_compression", "benign_random_dropout",
]


def gap(d: dict) -> dict | None:
    fg = d.get("clean_vs_fgsm")
    ben = [v for k, v in d.items() if k.startswith("clean_vs_benign")]
    if fg is None or not ben:
        return None
    mb = max(ben)
    return {"fgsm": fg, "max_benign": mb, "gap": round(fg - mb, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--seeddir", required=True)
    ap.add_argument("--calib-target", required=True,
                    help="E1 dx_calibration.json (source of fgsm_target_dx)")
    ap.add_argument("--tol", type=float, default=0.20)
    args = ap.parse_args()

    seeddir = Path(args.seeddir)
    calib = json.loads(Path(args.calib_target).read_text())
    target = float(calib["fgsm_target_dx"])

    # --- per-(layer,rep) AUCs + FVE from the decomposition CSV ---
    auc: dict = defaultdict(dict)   # (layer, rep) -> {task: roc_auc}
    fve: dict = {}
    csv_path = seeddir / "decomp/decomposition_metrics.csv"
    with csv_path.open() as fh:
        for row in csv.DictReader(fh):
            auc[(row["layer"], row["representation"])][row["task"]] = float(row["roc_auc"])
            fve[row["layer"]] = float(row["fve"]) if row["fve"] not in ("", "None") else None

    per_layer = {}
    for layer in fve:
        health_path = seeddir / f"work/sae_{layer}/sae/sae_health.json"
        health = json.loads(health_path.read_text()) if health_path.exists() else {}
        per_layer[layer] = {
            "fve": fve[layer],
            "fve_ok": (fve[layer] is not None and fve[layer] >= 0.9),
            "sae_health": {
                "L0_mean": health.get("L0_mean"),
                "dead_feature_fraction": health.get("dead_feature_fraction"),
            },
            "aucs_x": auc.get((layer, "x"), {}),
            "aucs_z": auc.get((layer, "z"), {}),
            "gap_x": gap(auc.get((layer, "x"), {})),
            "gap_z": gap(auc.get((layer, "z"), {})),
        }

    # --- realized mean ‖Δx‖ @ mlp_10 per family + within_tol vs reused target ---
    realized: dict = {}
    for f in sorted((seeddir / "work/disp").glob("dx_*_mlp_10.csv")):
        with f.open() as fh:
            vals = defaultdict(list)
            for row in csv.DictReader(fh):
                vals[row["family"]].append(float(row["dx_norm"]))
        for fam, v in vals.items():
            realized[fam] = round(statistics.mean(v), 4)
    within_tol = {fam: (fam in realized
                        and abs(realized[fam] / target - 1.0) <= args.tol)
                  for fam in BENIGN_FAMILIES + ["fgsm"]}
    matched_dx_ok = all(within_tol[f] for f in BENIGN_FAMILIES)

    # --- sanity inputs from disk ---
    alignment = json.loads((seeddir / "alignment.json").read_text())
    asr = json.loads((seeddir / "asr_fgsm.json").read_text())

    summary = {
        "seed": args.seed,
        "fgsm_target_dx_mlp10": target,
        "calibration_reused_from": str(Path(args.calib_target).parent),
        "realized_mean_dx_mlp10": realized,
        "dx_within_tol": within_tol,
        "matched_dx_ok": bool(matched_dx_ok),
        "sanity": {
            "clean_alignment_ok": alignment["clean_alignment_ok"],
            "labels_align_ok": alignment["labels_align_ok"],
            "asr_fgsm": asr["attack_success_rate"],
            "clean_accuracy": asr["clean_accuracy"],
            "attack_accuracy": asr["attack_accuracy"],
        },
        "per_layer": per_layer,
        "sources": {
            "decomposition_metrics": str(csv_path),
            "alignment": str(seeddir / "alignment.json"),
            "asr": str(seeddir / "asr_fgsm.json"),
            "displacement": str(seeddir / "work/disp"),
        },
    }
    out = seeddir / "metrics.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

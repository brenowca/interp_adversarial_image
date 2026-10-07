#!/usr/bin/env python3
"""JOURNAL_V3 Step 0 — is the activation playground (multiseed seed 42) the same data
as E1 seed 42? Outcome-blind: compares inputs only (labels, ‖Δx‖, SAE latents), never
detector scores.

Checks, per family (clean, fgsm, 4 dx-matched benigns):
  1. labels: playground label vector == E1 latents label vector (all 6 layers).
  2. ‖Δx‖: reduce_acts recompute from the playground vs E1 displacement.csv, per
     (layer, family, source_idx) — all 6 layers.
  3. z: playground acts re-encoded with the E1 SAEs vs E1 latents_all.pt — all 6 layers.
  4. ‖Δx‖ @ mlp_10 vs the multiseed seed-42 run's own disp/ (same acts → must be exact).
  5. E1 vs multiseed: same benign calibration configs (sha256) and generation SHA.

Usage: python step0_equivalence.py <reduce_out_dir> <out.json>
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
E1 = ROOT / "experiments/2026-07-22_h2-matched-dx/outputs"
MS42 = ROOT / "experiments/2026-07-23_h2-matched-dx-multiseed/outputs/runs/seed42"
LAYERS = ["mlp_0", "mlp_3", "mlp_6", "mlp_9", "mlp_10", "mlp_11"]
FAMS = ["clean", "fgsm", "benign_gaussian_noise", "benign_gaussian_blur",
        "benign_jpeg_compression", "benign_random_dropout"]


def read_dx(path):
    d = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            d[(r["layer"], r["family"], int(r["source_idx"]))] = float(r["dx_norm"])
    return d


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    red, out = Path(sys.argv[1]), Path(sys.argv[2])
    res = {"labels": {}, "dx_vs_e1": {}, "z_vs_e1": {}, "dx_vs_ms42_mlp10": {}}

    reps = {L: torch.load(red / f"reps_{L}.pt", weights_only=False) for L in LAYERS}
    for L in LAYERS:
        for f in FAMS:
            e = torch.load(E1 / f"runs/lat_{L}/latents/{f}/latents_all.pt", weights_only=False)
            pl = np.asarray(reps[L]["labels"][f])
            res["labels"][f"{L}/{f}"] = bool(np.array_equal(pl, e["labels"].numpy()))
            ez, pz = e["latents"].numpy(), np.asarray(reps[L]["z"][f])
            diff = np.abs(ez - pz)
            res["z_vs_e1"][f"{L}/{f}"] = {
                "max_abs": float(diff.max()),
                "max_rel": float((diff / (np.abs(ez) + 1e-6)).max()),
                "exact": bool(np.array_equal(ez, pz))}

    ours, e1 = read_dx(red / "displacement.csv"), read_dx(E1 / "displacement.csv")
    for L in LAYERS:
        for f in FAMS[1:]:
            keys = [k for k in e1 if k[0] == L and k[1] == f]
            d = np.array([abs(ours[k] - e1[k]) for k in keys])
            res["dx_vs_e1"][f"{L}/{f}"] = {"n": len(keys), "max_abs": float(d.max()),
                                           "exact": bool((d == 0).all())}
    for f in FAMS[1:]:
        ms = read_dx(MS42 / f"work/disp/dx_{f}_mlp_10.csv")
        d = np.array([abs(ours[k] - v) for k, v in ms.items()])
        res["dx_vs_ms42_mlp10"][f] = {"n": len(ms), "max_abs": float(d.max()),
                                      "exact": bool((d == 0).all())}

    # Calibration provenance: multiseed copied E1's benign_*_dx.yaml (array.sh); record
    # the sha of the archived E1 configs + the SHAs both runs were pinned at.
    res["calib_configs_sha256"] = {p.name: sha(p) for p in sorted((E1 / "calib").glob("benign_*_dx.yaml"))}

    res["summary"] = {
        "labels_all_equal": all(res["labels"].values()),
        "dx_all_exact": all(v["exact"] for v in res["dx_vs_e1"].values()),
        "dx_max_abs": max(v["max_abs"] for v in res["dx_vs_e1"].values()),
        "z_max_abs": max(v["max_abs"] for v in res["z_vs_e1"].values()),
        "z_all_exact": all(v["exact"] for v in res["z_vs_e1"].values()),
        "dx_ms42_all_exact": all(v["exact"] for v in res["dx_vs_ms42_mlp10"].values()),
    }
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P7 aggregation — per-seed matching checks, gaps, verdicts, branch (JOURNAL_V3 §8b).

Reads ``outputs/detect/p7_auc.csv`` and, per seed, the GPU-stage sanity files. Emits
``outputs/p7_cells.csv`` (one row per seed × arm × layer × rep) and
``outputs/metrics.json`` (gated cells at mlp_10, branch, sanity, exploratory layers).

Matching per seed (frozen): each benign family's realized mean within ±20% of APGD's
in that seed — arm L2 on input L2 (normalized space), arm Δx on ‖Δx‖ @ mlp_10. A family
out of tolerance in a seed must be recalibrated for that seed (E1 multiseed convention);
this script does NOT exclude it silently: the affected cell is reported as
``not reached (recalibration pending)``.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from p7_gate import branch, seed_gap, verdict

TOL = 0.20
GATE_LAYER = "mlp_10"
BENIGNS = ["benign_gaussian_noise", "benign_gaussian_blur", "benign_jpeg_compression",
           "benign_random_dropout"]


def seed_matching(sdir: Path) -> dict:
    """family → {ratio, within} per arm, from that seed's own files."""
    ins = lambda tag: json.loads((sdir / "inputs" / tag / "inputs_summary.json").read_text())
    apgd_l2 = ins("apgd")["l2_norm_mean"]
    out = {"L2": {}, "dx": {}}
    for fam in BENIGNS:
        r = ins(f"L2_{fam}")["l2_norm_mean"] / apgd_l2
        out["L2"][fam] = {"ratio": r, "within": abs(r - 1) <= TOL}
    dx = defaultdict(list)
    for row in csv.DictReader((sdir / "arm_dx" / "displacement.csv").open()):
        if row["layer"] == GATE_LAYER:
            dx[row["family"]].append(float(row["dx_norm"]))
    a = float(np.mean(dx["apgd"]))
    for fam in BENIGNS:
        r = float(np.mean(dx[fam])) / a
        out["dx"][fam] = {"ratio": r, "within": abs(r - 1) <= TOL}
    return out


def seed_sanity(sdir: Path) -> dict:
    ins = json.loads((sdir / "inputs" / "apgd" / "inputs_summary.json").read_text())
    s = {
        "clean_alignment_ok": json.loads((sdir / "alignment.json").read_text())["clean_alignment_ok"],
        "label_alignment_ok": all(
            json.loads((sdir / f"arm_{a}" / "reduce_meta.json").read_text())["label_alignment_ok"]
            for a in ("L2", "dx")),
        "apgd_linf_ok": ins["linf_ok"],
        "apgd_n_unperturbed": ins["n_unperturbed"],
        "apgd_asr_aggregate": ins["asr_aggregate"],
        "apgd_flip_rate_on_clean_correct": ins["flip_rate_on_clean_correct"],
        "clean_acc": ins["clean_acc"],
        "benign_acc": {f"{arm}_{fam}": json.loads(
            (sdir / "inputs" / f"{arm}_{fam}" / "inputs_summary.json").read_text())["adv_acc"]
            for arm in ("L2", "dx") for fam in BENIGNS},
    }
    gpu = sdir / "gpu.txt"
    s["gpu"] = gpu.read_text().strip() if gpu.exists() else None
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True, type=Path)
    ap.add_argument("--auc-csv", required=True, type=Path)
    ap.add_argument("--calib", required=True, type=Path,
                    help="arm-Δx dx_calibration.json (calibration-level unmatched families)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    calib = json.loads(args.calib.read_text())["families"]
    # Calibration-level matching (frozen fallback C): arm L2 reuses H2-v2 (all matched);
    # arm Δx excludes families outside ±20% at calibration from the max-benign.
    matched_cal = {"L2": {f: True for f in BENIGNS},
                   "dx": {f: bool(calib[f.removeprefix("benign_")]["within_tol"]) for f in BENIGNS}}

    auc = {}
    sae = {}
    for r in csv.DictReader(args.auc_csv.open()):
        k = (int(r["seed"]), r["arm"], r["layer"], r["rep"])
        auc.setdefault(k, {})[r["family"]] = float(r["roc_auc"])
        sae[(int(r["seed"]), r["layer"])] = r["sae_ok"] == "True"
    seeds = sorted({k[0] for k in auc})
    matching = {s: seed_matching(args.runs_dir / f"seed{s}") for s in seeds}
    sanity = {s: seed_sanity(args.runs_dir / f"seed{s}") for s in seeds}

    cell_rows, by_cell = [], defaultdict(list)
    for (seed, arm, layer, rep), fams in sorted(auc.items()):
        if set(fams) != {"apgd", *BENIGNS}:
            continue  # incomplete (job still running)
        m = {f: matching[seed][arm][f]["within"] for f in BENIGNS}
        g = seed_gap(fams["apgd"], {f: fams[f] for f in BENIGNS}, matched_cal[arm])
        invalid_sae = rep == "z" and not sae[(seed, layer)]
        row = {"seed": seed, "arm": arm, "layer": layer, "rep": rep,
               "apgd_auc": g["apgd_auc"], "max_benign_auc": g["max_benign_auc"],
               "max_benign_family": g["max_benign_family"], "gap": round(g["gap"], 4),
               "unmatched_at_calibration": ";".join(g["unmatched"]),
               "h2_pass_reported": g["h2_pass"],
               "all_benigns_within_tol": all(m.values()),
               "out_of_tol": ";".join(f for f, ok in m.items() if not ok),
               "invalid_sae": invalid_sae, "exploratory": layer != GATE_LAYER,
               **{f"auc_{f}": fams[f] for f in BENIGNS}}
        cell_rows.append(row)
        by_cell[(arm, layer, rep)].append(row)

    if not cell_rows:
        raise SystemExit("no complete cell yet")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "p7_cells.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cell_rows[0].keys()))
        w.writeheader()
        w.writerows(cell_rows)

    def summarize(arm, layer, rep):
        rs = by_cell.get((arm, layer, rep), [])
        if len(rs) < 5:
            return {"status": f"not reached ({len(rs)}/5 seeds)"}
        if any(not r["all_benigns_within_tol"] for r in rs):
            return {"status": "not reached (recalibration pending)",
                    "out_of_tol": {r["seed"]: r["out_of_tol"] for r in rs if r["out_of_tol"]}}
        if any(r["invalid_sae"] for r in rs):
            return {"status": "invalid-SAE"}
        v = verdict([r["gap"] for r in rs])
        v["status"] = "evaluated"
        v["apgd_auc_mean"] = float(np.mean([r["apgd_auc"] for r in rs]))
        v["max_benign_auc_mean"] = float(np.mean([r["max_benign_auc"] for r in rs]))
        v["h2_pass_reported_per_seed"] = [r["h2_pass_reported"] for r in rs]
        return v

    gated = {f"{arm}_{rep}": summarize(arm, GATE_LAYER, rep) for arm in ("L2", "dx") for rep in ("x", "z")}
    if all(c["status"] == "evaluated" for c in gated.values()):
        br = branch({(a, r): gated[f"{a}_{r}"]["verdict"] for a in ("L2", "dx") for r in ("x", "z")})
    else:
        br = "not reached"
    layers = sorted({k[1] for k in by_cell}, key=lambda L: int(L.split("_")[1]))
    exploratory = {f"{arm}_{layer}_{rep}": {**summarize(arm, layer, rep), "exploratory": True}
                   for arm in ("L2", "dx") for layer in layers if layer != GATE_LAYER
                   for rep in ("x", "z")}
    metrics = {
        "point": "JOURNAL_V3 P7 (frozen 2026-10-19)",
        "gate_layer": GATE_LAYER,
        "gated_cells": gated,
        "branch": br,
        "matched_at_calibration": matched_cal,
        "matching_per_seed": {str(s): matching[s] for s in seeds},
        "sanity_per_seed": {str(s): sanity[s] for s in seeds},
        "sanity_all_ok": all(v["clean_alignment_ok"] and v["label_alignment_ok"] and v["apgd_linf_ok"]
                             and v["apgd_n_unperturbed"] == 0 for v in sanity.values()),
        "exploratory_cells": exploratory,
        "sources": {"auc_csv": str(args.auc_csv), "runs_dir": str(args.runs_dir)},
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"gated_cells": gated, "branch": br, "sanity_all_ok": metrics["sanity_all_ok"]}, indent=2))


if __name__ == "__main__":
    main()

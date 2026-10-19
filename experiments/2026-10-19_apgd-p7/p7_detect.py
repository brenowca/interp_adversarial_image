#!/usr/bin/env python3
"""P7 CPU stage — per-family detection AUCs (CLAUDE.md §4) from the reduced reps.

For each seed × arm × layer × rep ∈ {x, z} and each family f ∈ {apgd, 4 benigns}:
clean vs f, logistic, grouped 5-fold by source image (``grouped_cv_auc``, the single
source of truth). Rows are joined by position only after asserting that the label
vectors of clean and f are identical (JOURNAL_V3 §1 rule 6); position = source image
because every family was collected from the same sorted file list (``file_order``
checked equal too).

The gate layer (mlp_10) runs first for every seed; other layers are exploratory.
Resumable: rows already in the CSV are skipped. Writes ``<out>/p7_auc.csv``.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from adv_interp.detection.evaluation import grouped_cv_auc

LAYERS = ["mlp_10", "mlp_0", "mlp_3", "mlp_6", "mlp_9", "mlp_11"]
GATE_LAYER = "mlp_10"
FAMILIES = ["apgd", "benign_gaussian_noise", "benign_gaussian_blur",
            "benign_jpeg_compression", "benign_random_dropout"]
COLS = ["seed", "arm", "layer", "rep", "family", "roc_auc", "roc_auc_std", "pr_auc",
        "n", "n_folds", "sae_fve", "sae_dead", "sae_ok", "exploratory"]


def hb(msg: str) -> None:
    print(f"===[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sae_health(template: str, layer: str) -> dict:
    h = json.loads((Path(template.replace("{layer}", layer)).parent / "sae_health.json").read_text())
    fve, dead = float(h["reconstruction_fve"]), float(h["dead_feature_fraction"])
    return {"sae_fve": round(fve, 4), "sae_dead": round(dead, 4), "sae_ok": fve >= 0.9 and dead <= 0.30}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True, type=Path, help="outputs/runs (seed*/arm_*/reps_*.pt)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--layers", nargs="+", default=LAYERS)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "p7_auc.csv"
    done = set()
    rows = []
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open()))
        done = {(int(r["seed"]), r["arm"], r["layer"], r["rep"], r["family"]) for r in rows}
        hb(f"resume: {len(done)} rows already present")

    def flush():
        with csv_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)

    # gate layer first across all seeds, then exploratory layers
    order = [(L, s) for L in args.layers for s in args.seeds]
    for layer, seed in order:
        sdir = args.runs_dir / f"seed{seed}"
        if not sdir.exists():
            hb(f"seed {seed}: missing {sdir}, skipped")
            continue
        sae_tmpl = json.loads((sdir / "timings.json").read_text())["sae_template"]
        health = sae_health(sae_tmpl, layer)
        apgd_x_ref = None
        for arm in ("L2", "dx"):
            payload = torch.load(sdir / f"arm_{arm}" / f"reps_{layer}.pt", weights_only=False)
            labels, order_ = payload["labels"], payload["file_order"]
            for rep in ("x", "z"):
                reps = payload[rep]
                if reps is None:
                    raise SystemExit(f"FAIL: no {rep} reps for seed {seed} {arm} {layer}")
                # The two arms collected APGD independently: their APGD reps must agree.
                if rep == "x" and arm == "L2":
                    apgd_x_ref = reps["apgd"]
                if rep == "x" and arm == "dx" and not np.allclose(reps["apgd"], apgd_x_ref, atol=1e-5):
                    raise SystemExit(f"FAIL: APGD x differs between arms (seed {seed}, {layer})")
                for fam in FAMILIES:
                    key = (seed, arm, layer, rep, fam)
                    if key in done:
                        continue
                    if not np.array_equal(labels["clean"], labels[fam]) or order_["clean"] != order_[fam]:
                        raise SystemExit(f"FAIL: label/file-order mismatch {key}")
                    xc, xf = reps["clean"], reps[fam]
                    X = np.concatenate([xc, xf])
                    y = np.concatenate([np.zeros(len(xc)), np.ones(len(xf))])
                    groups = np.concatenate([np.arange(len(xc)), np.arange(len(xf))])
                    t0 = time.time()
                    res = grouped_cv_auc(X, y, groups, n_splits=5)
                    rows.append({
                        "seed": seed, "arm": arm, "layer": layer, "rep": rep, "family": fam,
                        "roc_auc": round(res["roc_auc_mean"], 4),
                        "roc_auc_std": round(res["roc_auc_std"], 4),
                        "pr_auc": round(res["pr_auc_mean"], 4),
                        "n": res["n"], "n_folds": res["n_splits"], **health,
                        "exploratory": layer != GATE_LAYER,
                    })
                    done.add(key)
                    flush()
                    hb(f"seed={seed} arm={arm} {layer} {rep} {fam}: auc={res['roc_auc_mean']:.4f} "
                       f"({time.time() - t0:.0f}s)")
    flush()
    hb(f"DONE {len(rows)} rows → {csv_path}")


if __name__ == "__main__":
    main()

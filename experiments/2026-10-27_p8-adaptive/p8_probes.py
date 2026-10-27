#!/usr/bin/env python3
"""P8 — fold probes (the deployed detectors) for one seed, from the P7 reps (CPU).

For rep ∈ {x, z} at mlp_10: clean vs APGD-CE, ``grouped_cv_auc(return_models=True)``
(CLAUDE.md §4; amendment (iv)). Per fold k: scaler mean/scale, logistic coef/intercept,
held-out source positions, and τ_k = 95th percentile of the probe logit on that fold's
held-out CLEAN images (clean FPR 5%).

Sanity written to ``probes_check.json`` (no attack outcome is involved):
  * fold AUC mean equals the P7 ``p7_auc.csv`` value for the same seed/rep (4 d.p.);
  * the float32 torch score (attack precision) vs the float64 decision function: max |Δ|;
  * every source is held out in exactly one fold; n held-out clean per fold (≥ 300).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from adv_interp.detection.evaluation import grouped_cv_auc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--reps", required=True, type=Path, help="P7 seed*/arm_L2/reps_mlp_10.pt")
    ap.add_argument("--p7-auc", required=True, type=Path, help="P7 outputs/detect/p7_auc.csv")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    payload = torch.load(args.reps, weights_only=False)
    labels, order = payload["labels"], payload["file_order"]
    assert np.array_equal(labels["clean"], labels["apgd"]) and order["clean"] == order["apgd"]
    p7 = {r["rep"]: float(r["roc_auc"]) for r in csv.DictReader(args.p7_auc.open())
          if int(r["seed"]) == args.seed and r["arm"] == "L2" and r["layer"] == "mlp_10"
          and r["family"] == "apgd"}

    args.out.mkdir(parents=True, exist_ok=True)
    check = {"seed": args.seed, "reps": str(args.reps), "file_order": order["clean"]}
    for rep in ("x", "z"):
        xc, xa = payload[rep]["clean"].astype(np.float64), payload[rep]["apgd"].astype(np.float64)
        n = len(xc)
        X = np.concatenate([xc, xa])
        y = np.r_[np.zeros(n), np.ones(n)]
        g = np.r_[np.arange(n), np.arange(n)]
        res = grouped_cv_auc(X, y, g, n_splits=5, return_models=True)
        ms = res["models"]
        fold = np.full(n, -1)
        taus, n_clean, dmax = [], [], 0.0
        for k, m in enumerate(ms):
            te = m["test_idx"]
            src = te[te < n]
            assert np.array_equal(np.sort(src), np.sort(te[te >= n] - n)), "fold splits a source"
            fold[src] = k
            s64 = ((xc[src] - m["mean"]) / m["scale"]) @ m["coef"] + m["intercept"]
            f32 = lambda v: torch.as_tensor(v, dtype=torch.float32)
            s32 = ((((f32(xc[src]) - f32(m["mean"])) / f32(m["scale"])) * f32(m["coef"])).sum(-1)
                   + float(m["intercept"])).numpy()
            dmax = max(dmax, float(np.abs(s32 - s64).max()))
            taus.append(float(np.percentile(s64, 95)))
            n_clean.append(int(len(src)))
        assert (fold >= 0).all(), "a source is never held out"
        torch.save({
            "mean": torch.tensor(np.stack([m["mean"] for m in ms]), dtype=torch.float32),
            "scale": torch.tensor(np.stack([m["scale"] for m in ms]), dtype=torch.float32),
            "coef": torch.tensor(np.stack([m["coef"] for m in ms]), dtype=torch.float32),
            "intercept": torch.tensor([m["intercept"] for m in ms], dtype=torch.float32),
            "tau": torch.tensor(taus, dtype=torch.float32),
            "fold_of_source": torch.tensor(fold),
            "labels": torch.as_tensor(labels["clean"]),
            "file_order": order["clean"],
        }, args.out / f"probes_{rep}.pt")
        check[rep] = {
            "fold_auc_mean": round(res["roc_auc_mean"], 4),
            "p7_auc": p7.get(rep),
            "auc_equals_p7": p7.get(rep) == round(res["roc_auc_mean"], 4),
            "n_folds": len(ms),
            "tau_per_fold": taus,
            "n_heldout_clean_per_fold": n_clean,
            "n_heldout_clean_ok": min(n_clean) >= 300,
            "torch32_vs_float64_score_max_abs": dmax,
        }
    (args.out / "probes_check.json").write_text(json.dumps(check, indent=2))
    print(json.dumps({k: v for k, v in check.items() if k != "file_order"}, indent=2))


if __name__ == "__main__":
    main()

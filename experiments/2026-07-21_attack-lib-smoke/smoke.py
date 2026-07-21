#!/usr/bin/env python3
"""End-to-end smoke of the attack-plan keystone library on FROZEN real activations.

Validates (on a compute node — never the ~2GB login node, CLAUDE.md §6):
  - analysis.displacement.mean_pool_displacement  → per-family ‖Δx‖ at mlp_10
  - detection.scores.grouped_cv_scores            → per-example held-out scores; AUC
    must reproduce the decomposition x-AUCs (fgsm≈0.99, blur≈0.92) as a consistency check
  - analysis.collapse_test.collapse_test          → runs on a real (‖Δx‖, score, family)
    table under ONE detector (clean-vs-fgsm), family-blind scoring — the E5 object

Not the final E5 result — a plumbing + consistency smoke. Reads the 2026-06-30 decomp
acts_mlp10 dir (clean + fgsm + benigns).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from adv_interp.analysis.collapse_test import collapse_test
from adv_interp.analysis.displacement import mean_pool_displacement
from adv_interp.detection.scores import grouped_cv_scores

ACTS = Path(sys.argv[1])
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
FAMS = ["fgsm", "benign_gaussian_blur", "benign_gaussian_noise", "benign_random_dropout"]


def load(fam):
    xs = []
    for f in sorted(glob.glob(str(ACTS / fam / "batch_*.pt"))):
        d = torch.load(f, weights_only=False, map_location="cpu")
        k = next(k for k in d if "encoder_layer_10." in k)
        xs.append(d[k].float())
    return torch.cat(xs, 0)  # (N, T, D)


clean = load("clean")
clean_x = clean.mean(1).numpy()
per_family_auc, dx_mean = {}, {}
pooled_dx, pooled_family, per_fam_x = [], [], {}

for fam in FAMS:
    a = load(fam)
    dx = np.asarray(mean_pool_displacement(clean, a)["dx_norm"])
    fam_x = a.mean(1).numpy()
    per_fam_x[fam] = fam_x
    dx_mean[fam] = float(dx.mean())
    # consistency check — per-family held-out AUC on raw x (should match the decomp)
    X = np.concatenate([clean_x, fam_x])
    y = np.concatenate([np.zeros(len(clean_x)), np.ones(len(fam_x))])
    g = np.concatenate([np.arange(len(clean_x)), np.arange(len(fam_x))])
    sc = grouped_cv_scores(X, y, g, n_splits=5)
    per_family_auc[fam] = float(roc_auc_score(sc["y_true"], sc["score"]))
    pooled_dx.append(dx)
    pooled_family += [("fgsm" if fam == "fgsm" else "benign")] * len(dx)

# ONE detector (clean-vs-fgsm), family-blind scoring → the E5 collapse object
scaler = StandardScaler().fit(clean_x)
det = LogisticRegression(max_iter=1000).fit(
    scaler.transform(np.concatenate([clean_x, per_fam_x["fgsm"]])),
    np.concatenate([np.zeros(len(clean_x)), np.ones(len(clean_x))]))
pooled_score = np.concatenate([
    det.predict_proba(scaler.transform(per_fam_x[f]))[:, 1] for f in FAMS])
pooled_dx = np.concatenate(pooled_dx)
pooled_family = np.array(pooled_family)
ct = collapse_test(pooled_dx, pooled_score, pooled_family)

res = {
    "per_family_x_auc_gcv": per_family_auc,   # vs decomp: fgsm~0.989, blur~0.923, noise~0.672, dropout~0.705
    "displacement_mean_dx": dx_mean,           # the ‖Δx‖ axis, per family
    "collapse_test_one_detector": ct,          # family_adds_power over ‖Δx‖?
    "n_pooled": int(len(pooled_dx)),
}
json.dump(res, open(OUT / "smoke_results.json", "w"), indent=2, default=float)
print(json.dumps(res, indent=2, default=float))

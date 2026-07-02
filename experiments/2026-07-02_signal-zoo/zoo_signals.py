#!/usr/bin/env python3
"""Fase 5.2 — signal zoo. Compute the detection-signal family under the SAME
grouped-CV protocol, at ε=0.004, layer mlp_10, per family.

Reuses FROZEN artifacts: the activation dir assembled by the decomposition experiment
(`2026-06-30_decomp-eps0004/outputs/acts_mlp10`, family subdirs of raw activations)
and the ε=0.004 clean-only SAE. CPU-only; no model, no GPU, no re-attack.

Signals:
  S1..S5  — logistic on x / z / x_hat / r / ‖r‖   → READ from the decomposition CSV
            (already computed there; avoids recomputing the slow 768/1024-dim logistic).
  S6      — cosine to clean centroid on x          (dense SAEgis baseline)
  S7      — logistic on per-feature firing frequency (rare-feature / overlap proxy)
  S8      — Mahalanobis on x                        (Lee 2018 baseline; = 5.1b)
  N1/N2   — MLP (non-linear probe) on x / z         (5.1c)
  N3      — logistic on max-pooled x                (5.1c non-mean-pooled)

Fast signals (S6, S8) first, then S7, then the slow MLP/max-pool; gap-critical
families (fgsm + matched benigns) before ctrl/stego. CSV written incrementally
(timeout-safe). Output: outputs/zoo/zoo_metrics.csv
  {signal, family, eps, roc_auc, roc_auc_std, l2_measured, n}
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from adv_interp.detection.evaluation import grouped_cv_auc
from adv_interp.detection.signals import (
    grouped_cv_centroid_cosine,
    grouped_cv_mahalanobis,
    grouped_cv_mlp,
)
from adv_interp.sae.autoencoder import SparseAutoencoder

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]

# family order: gap-critical first (fgsm + matched benigns), then ctrl/stego.
FAM_ORDER = (
    ["fgsm"]
    + [f"benign_{t}" for t in ("gaussian_noise", "gaussian_blur", "jpeg_compression", "random_dropout")]
    + ["stego"]
    + [f"ctrl_{t}" for t in ("gaussian_noise", "gaussian_blur", "jpeg_compression", "random_dropout")]
)
# decomposition-CSV representation -> zoo signal id (S1..S5, read not recomputed)
DECOMP_S = {"x": "S1_logit_x", "z": "S2_logit_z", "x_hat": "S3_logit_xhat",
            "r": "S4_logit_r", "r_norm": "S5_logit_rnorm"}


def load_acts(src_dir: Path) -> torch.Tensor:
    files = sorted(f for f in src_dir.glob("batch_*.pt"))
    chunks = []
    for f in files:
        d = torch.load(f, weights_only=False, map_location="cpu")
        key = next(k for k in d if "encoder_layer_10." in k)
        chunks.append(d[key].float())
    return torch.cat(chunks, dim=0)  # (N, 197, 768)


@torch.no_grad()
def build_reps(acts: torch.Tensor, sae: SparseAutoencoder) -> dict:
    _, latent = sae(acts, return_latent=True)         # (N,197,1024)
    return {
        "x_mean": acts.mean(1).numpy(),               # (N,768)
        "z_mean": latent.mean(1).numpy(),             # (N,1024)
        "feat_freq": (latent > 0).float().mean(1).numpy(),  # (N,1024) firing freq
        "x_max": acts.max(1).values.numpy(),          # (N,768) non-mean-pooled
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acts-dir", default=str(
        REPO_ROOT / "experiments/2026-06-30_decomp-eps0004/outputs/acts_mlp10"))
    ap.add_argument("--sae", default=str(
        REPO_ROOT / "experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/sae/sae/sae.pt"))
    ap.add_argument("--decomp-csv", default=str(
        REPO_ROOT / "experiments/2026-06-30_decomp-eps0004/outputs/decomposition_metrics.csv"))
    ap.add_argument("--l2-json", default=str(
        REPO_ROOT / "experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval/metrics.json"))
    ap.add_argument("--out", default=str(EXP_DIR / "outputs/zoo"))
    ap.add_argument("--eps", default="0.004")
    ap.add_argument("--n-splits", type=int, default=5)
    args = ap.parse_args()

    acts_dir = Path(args.acts_dir)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "zoo_metrics.csv"
    t0 = time.time()

    l2 = json.load(open(args.l2_json))["l2_report"]
    def l2_of(fam):
        r = l2.get(fam) or l2.get("fgsm" if fam == "fgsm" else fam)
        return round(r["l2_mean"], 3) if r else ""

    sae = SparseAutoencoder(input_dim=768, latent_dim=1024, sparsity_coeff=0.1)
    sae.load_state_dict(torch.load(args.sae, map_location="cpu", weights_only=True))
    sae.eval()

    present = {p.name for p in acts_dir.iterdir() if p.is_dir()}
    fams = [f for f in FAM_ORDER if f in present]
    print(f"[{time.time()-t0:.0f}s] clean + families: {fams}")

    reps = {s: build_reps(load_acts(acts_dir / s), sae) for s in ["clean"] + fams}
    print(f"[{time.time()-t0:.0f}s] built reps for {len(reps)} sources")

    # --- S1..S5: read from the decomposition CSV (already computed) ---
    rows = []
    for r in csv.DictReader(open(args.decomp_csv)):
        if r["layer"] != "mlp_10":
            continue
        rep = r["representation"]
        if rep not in DECOMP_S or not r["task"].startswith("clean_vs_"):
            continue
        fam = r["task"][len("clean_vs_"):]
        if fam not in fams:
            continue
        rows.append({"signal": DECOMP_S[rep], "family": fam, "eps": args.eps,
                     "roc_auc": round(float(r["roc_auc"]), 4),
                     "roc_auc_std": round(float(r.get("roc_auc_std") or 0), 4),
                     "l2_measured": l2_of(fam), "n": r["n"]})

    def flush():
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["signal", "family", "eps", "roc_auc",
                                              "roc_auc_std", "l2_measured", "n"])
            w.writeheader(); w.writerows(rows)
    flush()
    print(f"[{time.time()-t0:.0f}s] merged {len(rows)} S1-S5 rows from decomp CSV")

    # --- new signals (fast → slow), gap-critical families first ---
    # (signal id, rep key, estimator)
    NEW = [
        ("S6_cos_x", "x_mean", grouped_cv_centroid_cosine),
        ("S8_maha_x", "x_mean", grouped_cv_mahalanobis),
        ("S7_featfreq", "feat_freq", grouped_cv_auc),
        ("N3_logit_xmax", "x_max", grouped_cv_auc),
        ("N1_mlp_x", "x_mean", grouped_cv_mlp),
        ("N2_mlp_z", "z_mean", grouped_cv_mlp),
    ]
    clean = reps["clean"]
    for sig, rk, est in NEW:
        for fam in fams:
            fr = reps[fam]
            X = np.concatenate([clean[rk], fr[rk]], axis=0)
            y = np.concatenate([np.zeros(len(clean[rk])), np.ones(len(fr[rk]))])
            groups = np.concatenate([np.arange(len(clean[rk])), np.arange(len(fr[rk]))])
            res = est(X, y, groups, n_splits=args.n_splits)
            rows.append({"signal": sig, "family": fam, "eps": args.eps,
                         "roc_auc": round(res["roc_auc_mean"], 4),
                         "roc_auc_std": round(res["roc_auc_std"], 4),
                         "l2_measured": l2_of(fam), "n": res["n"]})
            flush()
            print(f"[{time.time()-t0:.0f}s] {sig:14s} {fam:22s} AUC={res['roc_auc_mean']:.4f}")

    print(f"[{time.time()-t0:.0f}s] wrote {csv_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()

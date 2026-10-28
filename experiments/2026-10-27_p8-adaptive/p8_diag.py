#!/usr/bin/env python3
"""P8 diagnostics (JOURNAL_V3 §8c "Diagnostic" + amendment (ii)/(iii); Breno 2026-10-28 (a):
clean-correct images only, same filter on the P7 APGD-CE baseline). Reported, not gated —
except (ii), which decides branch A vs A′ and needs a threshold fixed before it runs
(``--retrained`` refuses to run without ``--retrained-threshold``).

Per seed × cell (x, z), at ε = 0.004:
  (i)  ‖Δx‖ @ mlp_10 (activation displacement, mean-pooled) and cos θ = cos(Δf, w/σ) of the
       fold probe that attacked the image (f = x for cell x, z for cell z; Δz = z(x′) − z(x)),
       for the adaptive set and for the P7 APGD-CE baseline on the same images; adaptive
       stratified by the successful λ (0.1 / 1 / 10 / fail).
  (iii) transfer: the P1 single detector (clean vs FGSM, mlp_10, same rep as the cell, fold
       of the image's source) scores the adaptive set and the APGD-CE baseline: AUC vs clean
       (out-of-fold) and detection rate at that probe's 5%-FPR τ. Seeds with P1 reps only.
  (ii)  retrained probe: grouped-CV AUC (CLAUDE.md §4) of clean vs adaptive features.

Writes outputs/diag/diag_metrics.json and outputs/diag/diag_per_example.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from adv_interp.detection.evaluation import grouped_cv_auc

EXP = Path(__file__).resolve().parent
REPO = EXP.parents[1]
P7 = REPO / "experiments/2026-10-19_apgd-p7/outputs/runs"
P1 = REPO / "experiments/2026-10-07_p1-single-detector/outputs/runs"
SEEDS = (42, 43, 44, 45, 46)
STRATA = {"0.1": 0.1, "1": 1.0, "10": 10.0, "fail": 0.0}


def run_dir(seed: int) -> Path:
    return EXP / ("outputs/pilot/seed42" if seed == 42 else f"outputs/runs/seed{seed}")


def summary(v: np.ndarray) -> dict:
    if v.size == 0:
        return {"n": 0}
    q = np.quantile(v, [0.25, 0.5, 0.75])
    return {"n": int(v.size), "mean": float(v.mean()), "q25": float(q[0]),
            "median": float(q[1]), "q75": float(q[2])}


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def p1_transfer(seed: int, cell: str, pos: np.ndarray, labels: np.ndarray,
                f_clean: np.ndarray, f_sets: dict) -> dict:
    """Fit the P1 single detector (clean vs FGSM, grouped CV) and score f_sets out-of-fold."""
    path = P1 / f"seed{seed}" / "reps_mlp_10.pt"
    if not path.exists():
        return {"status": "no P1 reps for this seed"}
    R = torch.load(path, weights_only=False)
    assert np.array_equal(R["labels"]["clean"][pos], labels), "P1 ↔ P8 source join failed"
    xc, xf = R[cell]["clean"].astype(np.float64), R[cell]["fgsm"].astype(np.float64)
    n = len(xc)
    res = grouped_cv_auc(np.concatenate([xc, xf]), np.r_[np.zeros(n), np.ones(n)],
                         np.r_[np.arange(n), np.arange(n)], return_models=True)
    fold = np.full(n, -1)
    taus = []
    for k, m in enumerate(res["models"]):
        src = m["test_idx"][m["test_idx"] < n]
        fold[src] = k
        taus.append(np.percentile(((xc[src] - m["mean"]) / m["scale"]) @ m["coef"] + m["intercept"], 95))
    M = res["models"]
    score = lambda F, p: np.array([((F[i] - M[fold[j]]["mean"]) / M[fold[j]]["scale"]) @ M[fold[j]]["coef"]
                                   + M[fold[j]]["intercept"] for i, j in enumerate(p)])
    s_clean = score(f_clean, pos)
    tau = np.array([taus[fold[j]] for j in pos])
    out = {"p1_clean_vs_fgsm_auc": res["roc_auc_mean"],
           "p1_clean_feat_vs_p8_max_abs": float(np.abs(xc[pos] - f_clean).max())}
    for name, F in f_sets.items():
        s = score(F, pos)
        out[name] = {"auc_vs_clean": float(roc_auc_score(np.r_[np.zeros(len(pos)), np.ones(len(pos))],
                                                         np.r_[s_clean, s])),
                     "detection_rate_at_p1_tau": float((s >= tau).mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--retrained", action="store_true", help="run (ii) — decides branch A/A′")
    ap.add_argument("--retrained-threshold", type=float, default=None,
                    help="frozen AUC threshold for 'retrained AUC high' (must be set by Breno)")
    args = ap.parse_args()
    if args.retrained and args.retrained_threshold is None:
        raise SystemExit("(ii) decides the branch: set --retrained-threshold (frozen by Breno) first")

    out_dir = EXP / "outputs/diag"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics, rows = {}, []
    for cell in ("x", "z"):
        metrics[cell] = {}
        for seed in SEEDS:
            d = run_dir(seed) / "cell_{}_eps0.004".format(cell)
            ex = [r for r in csv.DictReader((d / "per_example.csv").open()) if r["clean_correct"] == "True"]
            pos = np.array([int(r["source_pos"]) for r in ex])
            lam = np.array([float(r["lam_success"]) for r in ex])
            folds = np.array([int(r["fold"]) for r in ex])
            labels = np.array([int(r["label"]) for r in ex])
            F = torch.load(d / "feats.pt", weights_only=False)
            idx = {p: i for i, p in enumerate(F["source_pos"].tolist())}
            sel = np.array([idx[p] for p in pos])
            g = lambda k: F[k].numpy()[sel].astype(np.float64)
            x_c, x_a, f_c, f_a = g("x_clean"), g("x_adv"), g(f"{cell}_clean"), g(f"{cell}_adv")
            R7 = torch.load(P7 / f"seed{seed}" / "arm_L2" / "reps_mlp_10.pt", weights_only=False)
            assert np.array_equal(R7["labels"]["clean"][pos], labels), "P7 ↔ P8 source join failed"
            x7c, x7a = (R7["x"][k][pos].astype(np.float64) for k in ("clean", "apgd"))
            f7c, f7a = (R7[cell][k][pos].astype(np.float64) for k in ("clean", "apgd"))
            P = torch.load(run_dir(seed) / "probes" / f"probes_{cell}.pt", weights_only=False)
            wt = (P["coef"].double() / P["scale"].double()).numpy()[folds]  # w/σ = ∂s/∂f

            dx_ad, dx_7 = np.linalg.norm(x_a - x_c, axis=1), np.linalg.norm(x7a - x7c, axis=1)
            cos_ad, cos_7 = cosine(f_a - f_c, wt), cosine(f7a - f7c, wt)
            strat = {name: np.isclose(lam, v, rtol=1e-5) for name, v in STRATA.items()}
            m = {"n_clean_correct": int(len(pos)),
                 "dx_adaptive": summary(dx_ad), "dx_apgd_ce_p7": summary(dx_7),
                 "cos_adaptive": summary(cos_ad), "cos_apgd_ce_p7": summary(cos_7),
                 "by_successful_lambda": {name: {"dx": summary(dx_ad[mk]), "cos": summary(cos_ad[mk])}
                                          for name, mk in strat.items()},
                 "transfer_p1": p1_transfer(seed, cell, pos, labels, f_c,
                                            {"adaptive": f_a, "apgd_ce_p7": f7a})}
            if args.retrained:
                n = len(pos)
                r = grouped_cv_auc(np.concatenate([f_c, f_a]), np.r_[np.zeros(n), np.ones(n)],
                                   np.r_[np.arange(n), np.arange(n)])
                m["retrained_probe"] = {"roc_auc_mean": r["roc_auc_mean"], "roc_auc_std": r["roc_auc_std"]}
            metrics[cell][str(seed)] = m
            for i in range(len(pos)):
                rows.append({"cell": cell, "seed": seed, "source_pos": int(pos[i]), "fold": int(folds[i]),
                             "lam_success": float(lam[i]), "dx_adaptive": float(dx_ad[i]),
                             "dx_apgd_ce_p7": float(dx_7[i]), "cos_adaptive": float(cos_ad[i]),
                             "cos_apgd_ce_p7": float(cos_7[i])})
            print(f"cell={cell} seed={seed} done", flush=True)
        if args.retrained:
            aucs = [metrics[cell][str(s)]["retrained_probe"]["roc_auc_mean"] for s in SEEDS]
            metrics[cell]["retrained_probe_mean"] = float(np.mean(aucs))
            metrics[cell]["retrained_high"] = bool(np.mean(aucs) > args.retrained_threshold)
    metrics["meta"] = {"filter": "clean_correct (Breno 2026-10-28)", "eps": 0.004,
                       "retrained_threshold": args.retrained_threshold, "retrained_run": args.retrained}
    name = "diag_metrics.json" if not args.retrained else "diag_metrics_with_retrained.json"
    (out_dir / name).write_text(json.dumps(metrics, indent=2))
    with (out_dir / "diag_per_example.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_dir / name}")


if __name__ == "__main__":
    main()

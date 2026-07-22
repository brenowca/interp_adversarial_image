"""E4 — statistical-rigor package (nulls + gap CI) for the negative-result paper.

For a paper that leans on "at chance" and "no separation beyond magnitude", fold-std
alone understates variance (folds share one seed / one SAE / one attack draw). This
driver produces three additive, reporting-only artifacts on FROZEN mlp_10 SAE
z-latents (ε=0.004) — it never re-attacks, never retrains an SAE, never edits the
frozen `evaluation.py` / `signals.py`, and reads every headline number the pipeline
already produced from files on disk:

  (b) clean-vs-clean null  — split the SAME clean images into two disjoint random
      subsets, label them 0/1, run the canonical grouped-CV detector. No real
      clean/clean difference exists → AUC must sit at ≈0.5. Repeated over several
      random splits to give a distribution. Decisive support for "the pipeline yields
      chance when it must" (needed to back the stego-at-chance claim).

  (c) label-permutation null — permute clean/fgsm labels and recompute the grouped-CV
      AUC many times → a true chance distribution; locate the observed AUC against it
      (p-value). Uses `label_permutation_null` (frozen `grouped_cv_auc` inside).

  (a) H2 gap CI — the gap is AUC(clean-vs-fgsm) − AUC(clean-vs-benign_gaussian_blur)
      at mlp_10 in the z representation (blur is the MAX benign that defines the frozen
      gate gap = 0.199, metrics.json). Point value + paired bootstrap CI over source
      images (`paired_gap_ci`), plus single-AUC bootstrap CIs for each task, plus the
      independent 5-seed spread already measured in gap_robustness_summary.csv.

Estimators live in `adv_interp.detection.uncertainty`. The out-of-fold score emitter
here MIRRORS the frozen `grouped_cv_auc` protocol exactly (GroupKFold, StandardScaler
fit on the train fold, converged LBFGS logistic) so the scores fed to `paired_gap_ci`
are the same detector the canonical AUC uses — it does not re-implement or edit it.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from adv_interp.detection.evaluation import grouped_cv_auc
from adv_interp.detection.uncertainty import (
    bootstrap_auc_ci,
    label_permutation_null,
    paired_gap_ci,
)


def setup_logger(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("stat_package")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(out_dir / "stat_package.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def load_source_latents(source_dir: Path) -> np.ndarray:
    """Per-image SAE z-latents for one source folder as (N, D) float64.

    Mirrors `adv_interp.cli.evaluate_detector._load_source_latents`: prefer a merged
    `latents_all.pt`, else concat `batch_*.pt` (each dict has key 'latents').
    """
    merged = source_dir / "latents_all.pt"
    if merged.exists():
        data = torch.load(merged, map_location="cpu", weights_only=False)
        return data["latents"].float().numpy().astype(np.float64)
    chunks = []
    for pt in sorted(source_dir.glob("batch_*.pt")):
        data = torch.load(pt, map_location="cpu", weights_only=False)
        if "latents" in data:
            chunks.append(data["latents"].float())
    if not chunks:
        raise RuntimeError(f"No latents in {source_dir}")
    return torch.cat(chunks, dim=0).numpy().astype(np.float64)


def oof_scores(X, y, groups, n_splits=5, standardize=True, max_iter=1000) -> np.ndarray:
    """Out-of-fold detector scores under the SAME protocol as `grouped_cv_auc`.

    GroupKFold is deterministic (no shuffle) so every row lands in exactly one test
    fold and gets exactly one score. Standardizer + logistic are fit on the train fold
    only. Returns per-row P(adversarial), aligned to input row order.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))
    n_splits = max(2, min(n_splits, n_groups))
    gkf = GroupKFold(n_splits=n_splits)
    scores = np.full(len(y), np.nan, dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        if standardize:
            scaler = StandardScaler().fit(X[tr])
            Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
        else:
            Xtr, Xte = X[tr], X[te]
        clf = LogisticRegression(max_iter=max_iter).fit(Xtr, y[tr])
        scores[te] = clf.predict_proba(Xte)[:, 1]
    return scores


def clean_vs_clean_null(clean, n_repeats=10, n_splits=5, seed=0, logger=None) -> dict:
    """(b) Split the SAME clean images into two disjoint random subsets, label 0/1,
    and run the canonical grouped-CV detector. No real difference exists between two
    random halves of one clean-preprocessing distribution → AUC ≈ 0.5. Each image is
    its own source group (the two subsets are disjoint images). Repeated over
    `n_repeats` random partitions to give a distribution.
    """
    rng = np.random.RandomState(seed)
    n = len(clean)
    aucs = []
    for r in range(n_repeats):
        perm = rng.permutation(n)
        half = n // 2
        idx_a, idx_b = perm[:half], perm[half : 2 * half]
        X = np.concatenate([clean[idx_a], clean[idx_b]], axis=0)
        y = np.concatenate([np.zeros(len(idx_a)), np.ones(len(idx_b))])
        groups = np.arange(2 * half)  # every image its own group (disjoint images)
        res = grouped_cv_auc(X, y, groups, n_splits=n_splits)
        aucs.append(res["roc_auc_mean"])
        if logger:
            logger.info("    (b) split %2d/%d  clean-vs-clean AUC=%.4f", r + 1,
                        n_repeats, res["roc_auc_mean"])
    aucs = np.asarray(aucs, dtype=np.float64)
    return {
        "n_repeats": int(n_repeats),
        "n_per_subset": int(n // 2),
        "auc_mean": float(aucs.mean()),
        "auc_std": float(aucs.std()),
        "auc_min": float(aucs.min()),
        "auc_max": float(aucs.max()),
        "aucs": [float(a) for a in aucs],
        "note": ("two disjoint random subsets of the SAME clean latents (no second "
                 "independent preprocessing realization available on disk); any "
                 "deviation from 0.5 is finite-sample/optimization noise"),
    }


def read_5seed_gap(csv_path: Path, layer="mlp_10", rep="z", eps="0004") -> dict:
    """(a) multi-seed variance component: gap_z mean/std at mlp_10, ε=0.004 from the
    frozen gap-robustness summary (5 independent seeds = SAE retrain + re-attack)."""
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["eps"] == eps and row["layer"] == layer and row["rep"] == rep:
                return {
                    "source": str(csv_path),
                    "eps": eps, "layer": layer, "rep": rep,
                    "n_seeds": int(row["n_seeds"]),
                    "gap_mean": float(row["gap_mean"]),
                    "gap_std": float(row["gap_std"]),
                    "gap_minus_2std": float(row["gap_minus_2std"]),
                }
    raise RuntimeError(f"row eps={eps} layer={layer} rep={rep} not in {csv_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="E4 stat-rigor package (nulls + gap CI)")
    ap.add_argument("--clean-dir", required=True)
    ap.add_argument("--fgsm-dir", required=True)
    ap.add_argument("--benign-dir", required=True,
                    help="MAX-benign family that defines the gate gap (gaussian_blur).")
    ap.add_argument("--benign-name", default="benign_gaussian_blur")
    ap.add_argument("--gap-robustness-csv", required=True)
    ap.add_argument("--h2-metrics", required=True,
                    help="frozen h2-v2 metrics.json (canonical mean-of-folds gap).")
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-repeats-cvc", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.output)
    logger = setup_logger(out_dir)
    logger.info("=== E4 statistical-rigor package — mlp_10, z-rep, eps=0.004 ===")

    # ---- load frozen z-latents -------------------------------------------------
    logger.info("loading latents ...")
    clean = load_source_latents(Path(args.clean_dir))
    fgsm = load_source_latents(Path(args.fgsm_dir))
    benign = load_source_latents(Path(args.benign_dir))
    logger.info("  clean=%s  fgsm=%s  %s=%s", clean.shape, fgsm.shape,
                args.benign_name, benign.shape)
    assert clean.shape[0] == fgsm.shape[0] == benign.shape[0], "row-count mismatch"
    n = clean.shape[0]

    # ---- (c) label-permutation null on clean-vs-fgsm ---------------------------
    logger.info("(c) label-permutation null: clean vs fgsm (n_perm=%d) ...", args.n_perm)
    Xf = np.concatenate([clean, fgsm], axis=0)
    yf = np.concatenate([np.zeros(n), np.ones(n)])
    groups = np.concatenate([np.arange(n), np.arange(n)])  # clean_i & pert_i share id i
    perm_null = label_permutation_null(
        Xf, yf, groups, n_perm=args.n_perm, n_splits=args.n_splits, seed=args.seed)
    logger.info("    observed AUC=%.4f | null=%.4f±%.4f | p=%.4g",
                perm_null["auc_observed"], perm_null["null_mean"],
                perm_null["null_std"], perm_null["p_value"])

    # ---- (b) clean-vs-clean null ----------------------------------------------
    logger.info("(b) clean-vs-clean null (%d random splits) ...", args.n_repeats_cvc)
    cvc = clean_vs_clean_null(clean, n_repeats=args.n_repeats_cvc,
                              n_splits=args.n_splits, seed=args.seed, logger=logger)
    logger.info("    clean-vs-clean AUC = %.4f ± %.4f  [%.4f, %.4f]",
                cvc["auc_mean"], cvc["auc_std"], cvc["auc_min"], cvc["auc_max"])

    # ---- (a) gap point + CI ----------------------------------------------------
    logger.info("(a) H2 gap = AUC(fgsm) - AUC(%s), paired bootstrap ...",
                args.benign_name)
    # benign task shares the exact same clean rows / groups as the fgsm task
    Xb = np.concatenate([clean, benign], axis=0)
    yb = np.concatenate([np.zeros(n), np.ones(n)])
    # cross-check point AUCs against the frozen metrics.json (mean-of-folds)
    auc_fgsm = grouped_cv_auc(Xf, yf, groups, n_splits=args.n_splits)
    auc_benign = grouped_cv_auc(Xb, yb, groups, n_splits=args.n_splits)
    logger.info("    grouped_cv AUC  fgsm=%.4f  %s=%.4f  (mean-of-folds gap=%.4f)",
                auc_fgsm["roc_auc_mean"], args.benign_name,
                auc_benign["roc_auc_mean"],
                auc_fgsm["roc_auc_mean"] - auc_benign["roc_auc_mean"])

    s_fgsm = oof_scores(Xf, yf, groups, n_splits=args.n_splits)
    s_benign = oof_scores(Xb, yb, groups, n_splits=args.n_splits)
    gap_ci = paired_gap_ci(yf, s_fgsm, yb, s_benign, groups,
                           n_boot=args.n_boot, seed=args.seed)
    ci_fgsm = bootstrap_auc_ci(yf, s_fgsm, groups, n_boot=args.n_boot, seed=args.seed)
    ci_benign = bootstrap_auc_ci(yb, s_benign, groups, n_boot=args.n_boot, seed=args.seed)
    logger.info("    paired gap=%.4f  95%% CI [%.4f, %.4f]",
                gap_ci["gap"], gap_ci["lo"], gap_ci["hi"])
    logger.info("    AUC(fgsm)=%.4f CI[%.4f,%.4f] | AUC(%s)=%.4f CI[%.4f,%.4f]",
                ci_fgsm["auc"], ci_fgsm["lo"], ci_fgsm["hi"], args.benign_name,
                ci_benign["auc"], ci_benign["lo"], ci_benign["hi"])

    # frozen canonical gap (mean-of-folds) + 5-seed spread, read from files
    h2 = json.loads(Path(args.h2_metrics).read_text())
    canonical_gap = {
        "source": str(args.h2_metrics),
        "auc_on_fgsm": h2["gate"]["auc_on_fgsm"],
        "max_auc_on_benign": h2["gate"]["max_auc_on_benign"],
        "gap": h2["gate"]["gap"],
        "definition": "mean-of-folds AUC(fgsm) - max mean-of-folds AUC(matched benign)",
    }
    seed5 = read_5seed_gap(Path(args.gap_robustness_csv))
    logger.info("    canonical mean-of-folds gap (metrics.json) = %.4f", canonical_gap["gap"])
    logger.info("    5-seed gap_z = %.4f ± %.4f (n=%d, gap-robustness)",
                seed5["gap_mean"], seed5["gap_std"], seed5["n_seeds"])

    # ---- write single citable artifact ----------------------------------------
    report = {
        "meta": {
            "generated": datetime.now().isoformat(timespec="seconds"),
            "layer": "mlp_10", "rep": "z", "eps": "0.004",
            "n_per_source": int(n), "n_splits": int(args.n_splits),
            "n_boot": int(args.n_boot), "n_perm": int(args.n_perm),
            "seed": int(args.seed),
            "inputs": {
                "clean": args.clean_dir, "fgsm": args.fgsm_dir,
                "benign_max": args.benign_dir,
            },
        },
        "b_clean_vs_clean_null": cvc,
        "c_label_permutation_null": perm_null,
        "a_gap": {
            "definition": ("AUC(clean-vs-fgsm) - AUC(clean-vs-%s) at mlp_10, z-rep"
                           % args.benign_name),
            "benign_family": args.benign_name,
            "canonical_mean_of_folds": canonical_gap,
            "grouped_cv_crosscheck": {
                "auc_fgsm": auc_fgsm["roc_auc_mean"],
                "auc_fgsm_std": auc_fgsm["roc_auc_std"],
                "auc_benign": auc_benign["roc_auc_mean"],
                "auc_benign_std": auc_benign["roc_auc_std"],
                "gap": auc_fgsm["roc_auc_mean"] - auc_benign["roc_auc_mean"],
            },
            "paired_bootstrap": {
                "gap_point": gap_ci["gap"], "ci_lo": gap_ci["lo"],
                "ci_hi": gap_ci["hi"], "ci_level": 0.95,
                "note": ("gap_point = full-sample AUC on out-of-fold scores; differs "
                         "slightly from mean-of-folds canonical gap"),
            },
            "per_task_bootstrap_ci": {
                "fgsm": ci_fgsm, args.benign_name: ci_benign,
            },
            "multi_seed_spread": seed5,
        },
    }
    out_json = out_dir / "stat_package.json"
    out_json.write_text(json.dumps(report, indent=2))
    logger.info("wrote %s", out_json)
    logger.info("=== DONE ===")


if __name__ == "__main__":
    main()

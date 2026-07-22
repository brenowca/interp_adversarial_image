#!/usr/bin/env python3
"""E8 — Mahalanobis-on-raw-activations baseline (Lee et al. 2018).

The reviewer's mandatory OOD baseline. Class-conditional Gaussian fit on TRAIN-fold
clean rows + Mahalanobis distance score on mean-pooled RAW activations `x`, using the
SAME frozen grouped-CV protocol as every citable AUC in this repo. If a generic
off-manifold distance reproduces the logistic-probe-on-x AUCs across layers/families,
that is independent support for the generic-displacement reading.

Reuses FROZEN activations on disk (no model, no GPU, no re-attack). CPU-only. Runs via
sbatch (activation loads exceed the ~2GB login node). Estimator is imported unmodified
from `adv_interp.detection.signals.grouped_cv_mahalanobis` (frozen schema). We only
mean-pool `x` and build clean-vs-family tasks; we do NOT edit signals.py/evaluation.py.

Two activation sources (both frozen upstream artifacts):
  1. decomp-eps0004 mlp_10 (ε=0.004): clean + fgsm + benign_* + ctrl_* + stego.
     logit-x reference = experiments/2026-06-30_decomp-eps0004/outputs/
     decomposition_metrics.csv (representation == 'x').
  2. gap-robustness cells mlp_0/6/10 (ε∈{0.002,0.004}, seeds 42..46): clean + fgsm +
     benign_*. Mahalanobis averaged over the 5 seeds per (eps, layer, family); logit-x
     reference = per-cell CSVs (representation == 'x'), averaged over the same seeds.

Outputs:
  outputs/maha_vs_logit.csv        — summary {source,eps,layer,family,maha_auc,maha_std,
                                       logit_auc_ref,delta} (delta = maha - logit)
  outputs/maha_gap_per_seed.csv    — per-seed gap-source rows (traceability)
"""
from __future__ import annotations

import argparse
import csv
import logging
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from adv_interp.detection.signals import grouped_cv_mahalanobis

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]

DECOMP_ACTS = REPO_ROOT / "experiments/2026-06-30_decomp-eps0004/outputs/acts_mlp10"
DECOMP_REF_CSV = REPO_ROOT / "experiments/2026-06-30_decomp-eps0004/outputs/decomposition_metrics.csv"
GAP_RUNS = REPO_ROOT / "experiments/2026-07-02_gap-robustness/outputs/runs"
GAP_CELLS_DIR = REPO_ROOT / "experiments/2026-07-02_gap-robustness/outputs/cells"

GAP_LAYERS = [("mlp_0", 0), ("mlp_6", 6), ("mlp_10", 10)]
GAP_SEEDS = [42, 43, 44, 45, 46]
GAP_EPS = ["0002", "0004"]
N_SPLITS = 5


def setup_logger(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("maha_baseline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(out_dir / "maha_baseline.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def pick_layer_key(d: dict, num: int) -> str:
    """Select the activation key for encoder_layer_<num> (handles multi-key files)."""
    want = f"encoder_layer_{num}."
    keys = [k for k in d if k != "labels"]
    matches = [k for k in keys if want in k]
    if len(matches) == 1:
        return matches[0]
    if len(keys) == 1:
        return keys[0]
    if matches:
        return matches[0]
    raise KeyError(f"No activation key for layer {num} in {list(d)}")


@torch.no_grad()
def load_pooled(src_dir: Path, num: int) -> np.ndarray:
    """Load all batch_*.pt in src_dir, select layer <num>, mean-pool over tokens.

    Returns (N, D) float64. Full-token tensors are freed immediately after pooling
    so peak memory stays ~one family's worth, not the whole source set.
    """
    files = sorted(f for f in src_dir.glob("batch_*.pt"))
    if not files:
        raise RuntimeError(f"No batch_*.pt in {src_dir}")
    chunks = []
    for f in files:
        data = torch.load(f, map_location="cpu", weights_only=False)
        key = pick_layer_key(data, num)
        act = data[key].float()          # (b, 197, 768)
        chunks.append(act.mean(dim=1))   # (b, 768)  — pool then drop full tensor
        del data, act
    return torch.cat(chunks, dim=0).numpy().astype(np.float64)


def maha_task(clean: np.ndarray, adv: np.ndarray) -> dict:
    """Clean-vs-family grouped-CV Mahalanobis. group = source-image id (shared)."""
    n_c, n_a = clean.shape[0], adv.shape[0]
    X = np.concatenate([clean, adv], axis=0)
    y = np.concatenate([np.zeros(n_c), np.ones(n_a)])
    groups = np.concatenate([np.arange(n_c), np.arange(n_a)])
    return grouped_cv_mahalanobis(X, y, groups, n_splits=N_SPLITS)


# ---------- logit-x references from frozen CSVs ----------

def load_decomp_logit_ref() -> dict:
    """{family: logit_x_auc} from decomposition_metrics.csv (representation=='x')."""
    ref = {}
    with DECOMP_REF_CSV.open() as f:
        for row in csv.DictReader(f):
            if row["representation"] == "x" and row["task"].startswith("clean_vs_"):
                fam = row["task"][len("clean_vs_"):]
                ref[fam] = float(row["roc_auc"])
    return ref


def load_gap_logit_ref() -> dict:
    """{(eps, layer, family): mean logit_x_auc over seeds} from per-cell CSVs."""
    acc = defaultdict(list)
    for eps in GAP_EPS:
        for seed in GAP_SEEDS:
            csv_path = GAP_CELLS_DIR / f"cell_{eps}_seed{seed}.csv"
            if not csv_path.exists():
                continue
            with csv_path.open() as f:
                for row in csv.DictReader(f):
                    if row["representation"] != "x":
                        continue
                    if not row["task"].startswith("clean_vs_"):
                        continue
                    fam = row["task"][len("clean_vs_"):]
                    acc[(eps, row["layer"], fam)].append(float(row["roc_auc"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


# ---------- driver ----------

def run_decomp(logger, summary_rows) -> None:
    logger.info("=== SOURCE 1: decomp mlp_10 (ε=0.004) ===")
    logit_ref = load_decomp_logit_ref()
    families = sorted(p.name for p in DECOMP_ACTS.iterdir()
                      if p.is_dir() and p.name != "clean")
    t0 = time.time()
    clean = load_pooled(DECOMP_ACTS / "clean", 10)
    logger.info("  clean loaded n=%d dim=%d (%.0fs)", clean.shape[0], clean.shape[1], time.time() - t0)
    for fam in families:
        adv = load_pooled(DECOMP_ACTS / fam, 10)
        res = maha_task(clean, adv)
        ref = logit_ref.get(fam)
        summary_rows.append({
            "source": "decomp", "eps": "0004", "layer": "mlp_10", "family": fam,
            "maha_auc": round(res["roc_auc_mean"], 4),
            "maha_std": round(res["roc_auc_std"], 4),
            "logit_auc_ref": round(ref, 4) if ref is not None else "",
            "delta": round(res["roc_auc_mean"] - ref, 4) if ref is not None else "",
        })
        logger.info("  %-28s maha=%.4f  logit_x=%s  (%.0fs)",
                    fam, res["roc_auc_mean"],
                    f"{ref:.4f}" if ref is not None else "?", time.time() - t0)
        del adv


def run_gap(logger, summary_rows, per_seed_rows) -> None:
    logger.info("=== SOURCE 2: gap-robustness mlp_0/6/10 (ε=0.002,0.004; seeds 42..46) ===")
    logit_ref = load_gap_logit_ref()
    # per (eps, layer, family): collect maha AUC over seeds
    maha_acc = defaultdict(list)
    for eps in GAP_EPS:
        for seed in GAP_SEEDS:
            act_root = GAP_RUNS / f"cell_{eps}_seed{seed}" / "acts" / "activations"
            if not (act_root / "clean").is_dir():
                logger.warning("  missing %s, skipping", act_root)
                continue
            families = sorted(p.name for p in act_root.iterdir()
                              if p.is_dir() and p.name != "clean")
            t0 = time.time()
            # load clean once → pool all 3 layers
            clean_by_layer = {name: load_pooled(act_root / "clean", num)
                              for name, num in GAP_LAYERS}
            for fam in families:
                adv_by_layer = {name: load_pooled(act_root / fam, num)
                                for name, num in GAP_LAYERS}
                for name, _ in GAP_LAYERS:
                    res = maha_task(clean_by_layer[name], adv_by_layer[name])
                    maha_acc[(eps, name, fam)].append(res["roc_auc_mean"])
                    per_seed_rows.append({
                        "eps": eps, "seed": seed, "layer": name, "family": fam,
                        "maha_auc": round(res["roc_auc_mean"], 4),
                        "maha_fold_std": round(res["roc_auc_std"], 4),
                    })
                del adv_by_layer
            logger.info("  cell ε=%s seed=%d done (%d families × 3 layers, %.0fs)",
                        eps, seed, len(families), time.time() - t0)
            del clean_by_layer
    # aggregate over seeds
    for (eps, name, fam), vals in sorted(maha_acc.items()):
        ref = logit_ref.get((eps, name, fam))
        m = float(np.mean(vals))
        s = float(statistics.pstdev(vals)) if len(vals) > 1 else 0.0
        summary_rows.append({
            "source": "gap", "eps": eps, "layer": name, "family": fam,
            "maha_auc": round(m, 4),
            "maha_std": round(s, 4),  # std ACROSS seeds
            "logit_auc_ref": round(ref, 4) if ref is not None else "",
            "delta": round(m - ref, 4) if ref is not None else "",
        })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(EXP_DIR / "outputs"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    logger = setup_logger(out_dir)
    t0 = time.time()

    summary_rows: list[dict] = []
    per_seed_rows: list[dict] = []

    run_decomp(logger, summary_rows)
    run_gap(logger, summary_rows, per_seed_rows)

    summary_csv = out_dir / "maha_vs_logit.csv"
    with summary_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "source", "eps", "layer", "family", "maha_auc", "maha_std",
            "logit_auc_ref", "delta"])
        w.writeheader()
        w.writerows(summary_rows)
    logger.info("wrote %s (%d rows)", summary_csv, len(summary_rows))

    per_seed_csv = out_dir / "maha_gap_per_seed.csv"
    with per_seed_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "eps", "seed", "layer", "family", "maha_auc", "maha_fold_std"])
        w.writeheader()
        w.writerows(per_seed_rows)
    logger.info("wrote %s (%d rows)", per_seed_csv, len(per_seed_rows))

    # quick console summary: maha vs logit correlation and mlp_10 fgsm/benign
    pairs = [(r["logit_auc_ref"], r["maha_auc"]) for r in summary_rows
             if isinstance(r["logit_auc_ref"], float)]
    if pairs:
        lo, ma = zip(*pairs)
        if len(pairs) > 2:
            r = float(np.corrcoef(lo, ma)[0, 1])
            logger.info("Pearson r(logit_x, maha_x) over %d matched tasks = %.3f",
                        len(pairs), r)
    logger.info("DONE (%.0fs total)", time.time() - t0)


if __name__ == "__main__":
    main()

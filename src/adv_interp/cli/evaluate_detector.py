"""Evaluate detection of each attack family from SAE latents.

Canonical protocol (see adv_interp.detection.evaluation):
- **per-family**: clean vs ONE family at a time (never pools fgsm+stego);
- **grouped k-fold CV**: a logistic detector trained/tested per fold, with all
  perturbations of the same source image kept in one fold (no identity leakage);
- **standardized** features, **converged** logistic.

This replaces the previous path (load a pre-trained detector, evaluate it
in-sample on the pooled clean+{fgsm,stego} set). The old behaviour — and the
separate `train_detector` step it depended on — is recoverable via git history.

Usage:
  python -m adv_interp.cli.evaluate_detector \
      --latents-dir outputs/runs/sae_<suffix>/latents \
      --output outputs/runs/eval_<suffix> \
      [--clean-substrings clean] [--n-splits 5]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from adv_interp.detection.evaluation import grouped_cv_auc, h2_gate
from adv_interp.utils.logging import setup_logger


def _is_clean(name: str, clean_tokens: Iterable[str]) -> bool:
    low = name.lower()
    return any(tok in low for tok in clean_tokens)


def _load_source_latents(source_dir: Path) -> np.ndarray:
    """Load per-image latents for one source folder as (N, D)."""
    merged = source_dir / "latents_all.pt"
    if merged.exists():
        data = torch.load(merged, map_location="cpu", weights_only=False)
        return data["latents"].float().numpy()
    chunks = []
    for pt in sorted(source_dir.glob("batch_*.pt")):
        data = torch.load(pt, map_location="cpu", weights_only=False)
        if "latents" in data:
            chunks.append(data["latents"].float())
    if not chunks:
        raise RuntimeError(f"No latents in {source_dir}")
    return torch.cat(chunks, dim=0).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-family grouped-CV detection eval")
    parser.add_argument("--latents-dir", required=True,
                        help="Dir with per-source subfolders (clean/, fgsm/, ...).")
    parser.add_argument("--output", required=True, help="Output dir for metrics.")
    parser.add_argument("--clean-substrings", default="clean",
                        help="Comma-separated substrings identifying the clean source.")
    parser.add_argument("--n-splits", type=int, default=5, help="GroupKFold folds.")
    args = parser.parse_args()

    run_dir = Path(args.output)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir, "evaluate_detector")
    clean_tokens = [t.strip().lower() for t in args.clean_substrings.split(",") if t.strip()]

    latents_dir = Path(args.latents_dir)
    sources = {p.name: p for p in sorted(latents_dir.iterdir()) if p.is_dir()}
    clean_names = [n for n in sources if _is_clean(n, clean_tokens)]
    if not clean_names:
        raise RuntimeError(f"No clean source under {latents_dir} (subdirs: {list(sources)})")
    clean_name = clean_names[0]
    clean = _load_source_latents(sources[clean_name])
    families = [n for n in sources if n != clean_name]
    logger.info("clean=%s (n=%d) | families=%s", clean_name, len(clean), families)

    per_family = {}
    for fam in families:
        fl = _load_source_latents(sources[fam])
        X = np.concatenate([clean, fl], axis=0)
        y = np.concatenate([np.zeros(len(clean)), np.ones(len(fl))])
        # group = source-image id; clean_i and fam_i share id i (same dataset order)
        groups = np.concatenate([np.arange(len(clean)), np.arange(len(fl))])
        res = grouped_cv_auc(X, y, groups, n_splits=args.n_splits)
        per_family[fam] = res
        logger.info("  %-22s roc_auc=%.4f±%.4f pr_auc=%.4f (n=%d, %d folds)",
                    fam, res["roc_auc_mean"], res["roc_auc_std"],
                    res["pr_auc_mean"], res["n"], res["n_splits"])

    report = {"clean_source": clean_name, "n_splits": args.n_splits, "per_family": per_family}

    # H2 gate when the adversarial family (fgsm OR pgd) and >=1 benign family are
    # both present, measured the SAME way (isolated). Fixes the old
    # cross_validation.sh asymmetry. The positive is the attack family, never a
    # benign/ctrl/stego one; detected generically so PGD runs gate the same as FGSM.
    pos_keys = [f for f in per_family if "fgsm" in f.lower() or "pgd" in f.lower()]
    benign_keys = [f for f in per_family if "benign" in f.lower()]
    if pos_keys and benign_keys:
        pos_auc = per_family[pos_keys[0]]["roc_auc_mean"]
        benign_aucs = [per_family[b]["roc_auc_mean"] for b in benign_keys]
        report["gate"] = h2_gate(pos_auc, benign_aucs)
        report["gate"]["positive_family"] = pos_keys[0]
        logger.info("  H2 gate (%s): gap=%.4f pass=%s", pos_keys[0],
                    report["gate"]["gap"], report["gate"]["H2_pass"])

    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("wrote %s", run_dir / "metrics.json")


if __name__ == "__main__":
    main()

"""Emit per-example held-out detector scores for every family.

Same layout + per-family protocol as ``evaluate_detector`` (a latents dir with
per-source subfolders ``clean/``, ``fgsm/``, ...), but instead of reducing each
clean-vs-one-family task to a scalar AUC, this captures the out-of-fold
per-example score via ``detection.scores.grouped_cv_scores`` — the E5 substrate.

For each family, the task is clean-vs-that-family (grouped k-fold CV, standardized
features, converged logistic). Every clean and perturbed example is scored exactly
once, out-of-fold, by a model that never saw its source image.

Output CSV columns: ``source_idx, family, eps, layer, rep, score, y_true, fold``.
Both classes of a task carry the same ``family`` tag (it names the comparison);
``y_true`` distinguishes clean (0) from the perturbed family (1).

Usage:
  python -m adv_interp.cli.emit_scores \
      --latents-dir .../sae_<suffix>/latents \
      --eps 0.004 --layer mlp_10 --rep z \
      --output .../outputs/scores.csv [--clean-substrings clean] [--n-splits 5]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from adv_interp.detection.scores import grouped_cv_scores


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
    ap = argparse.ArgumentParser(description="Per-example held-out detector scores per family")
    ap.add_argument("--latents-dir", required=True,
                    help="Dir with per-source subfolders (clean/, fgsm/, ...).")
    ap.add_argument("--output", required=True, help="Output CSV path.")
    ap.add_argument("--clean-substrings", default="clean",
                    help="Comma-separated substrings identifying the clean source.")
    ap.add_argument("--n-splits", type=int, default=5, help="GroupKFold folds.")
    ap.add_argument("--eps", default="", help="Attack epsilon (recorded in the CSV).")
    ap.add_argument("--layer", default="", help="Target layer (recorded in the CSV).")
    ap.add_argument("--rep", default="z", help="Representation tag (recorded in the CSV).")
    args = ap.parse_args()

    clean_tokens = [t.strip().lower() for t in args.clean_substrings.split(",") if t.strip()]
    latents_dir = Path(args.latents_dir)
    sources = {p.name: p for p in sorted(latents_dir.iterdir()) if p.is_dir()}
    clean_names = [n for n in sources if _is_clean(n, clean_tokens)]
    if not clean_names:
        raise RuntimeError(f"No clean source under {latents_dir} (subdirs: {list(sources)})")
    clean_name = clean_names[0]
    clean = _load_source_latents(sources[clean_name])
    families = [n for n in sources if n != clean_name]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_idx", "family", "eps", "layer", "rep", "score", "y_true", "fold"])
        for fam in families:
            fl = _load_source_latents(sources[fam])
            X = np.concatenate([clean, fl], axis=0)
            y = np.concatenate([np.zeros(len(clean)), np.ones(len(fl))])
            # group = source-image id; clean_i and fam_i share id i (same dataset order)
            groups = np.concatenate([np.arange(len(clean)), np.arange(len(fl))])
            res = grouped_cv_scores(X, y, groups, n_splits=args.n_splits)
            for i in range(len(res["score"])):
                w.writerow([int(res["source_idx"][i]), fam, args.eps, args.layer, args.rep,
                            float(res["score"][i]), int(res["y_true"][i]), int(res["fold"][i])])
                n_rows += 1
            print(f"  {fam}: {len(res['score'])} scored rows")
    print(f"wrote {out_path} ({n_rows} rows, families={families})")


if __name__ == "__main__":
    main()

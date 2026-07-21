"""E9 driver — token-resolved probe on stego (defends L4).

Tests whether stego's chance-level detection AUC is a real signal-absence or a
mean-pooling artifact. Mean-pool dilutes a localized watermark by 1/T; probing
CLS / max-over-tokens / per-token sees a localized shift undiluted.

Reuses:
  - FROZEN evaluation contract: `grouped_cv_auc` (src/adv_interp/detection/evaluation.py)
  - library Unit D: `token_features` / `token_resolved_auc`
    (src/adv_interp/analysis/token_probe.py)
  - raw (N, T, D) activation loader: `load_source_activations`
    (src/adv_interp/cli/compute_displacement.py)
  - frozen stego + clean activations at mlp_10, ε=0.004 (symlinked dirs).

All four pooling views (meanpool, cls, maxpool, per-token) are computed on the
SAME raw activations x through the SAME grouped_cv_auc, so meanpool here is the
apples-to-apples baseline (raw-x mean-pool ≈ 0.5423 from decomposition_metrics.csv;
the zoo 0.519 is the SAE-latent z representation, a different feature space).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed

from adv_interp.detection.evaluation import grouped_cv_auc
from adv_interp.analysis.token_probe import token_resolved_auc
from adv_interp.cli.compute_displacement import load_source_activations


def stamp() -> str:
    return time.strftime("%H:%M:%S")


def hb(msg: str) -> None:
    print(f"===[{stamp()}] {msg}", flush=True)


def _score_token(t: int, Xt: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int) -> dict:
    """One token position through the FROZEN grouped_cv_auc (canonical max_iter=1000)."""
    res = grouped_cv_auc(Xt, y, groups, n_splits=n_splits)
    return {"token": int(t),
            "roc_auc_mean": res["roc_auc_mean"],
            "roc_auc_std": res["roc_auc_std"],
            "pr_auc_mean": res["pr_auc_mean"]}


def per_token_scan(clean: torch.Tensor, stego: torch.Tensor, n_splits: int,
                   n_jobs: int) -> list[dict]:
    """Probe each token position separately: clean[:, t, :] vs stego[:, t, :].

    A localized watermark confined to one token is detectable here even when the
    mean-pool washes it out. Each position uses the frozen grouped_cv_auc (identical
    protocol to the pooled probes); the 197 independent positions are fanned out
    across CPUs with joblib — parallelism only, the per-position numbers are unchanged.
    """
    n_c, T, _ = clean.shape
    n_p = stego.shape[0]
    groups = np.concatenate([np.arange(n_c), np.arange(n_p)])
    y = np.concatenate([np.zeros(n_c, dtype=int), np.ones(n_p, dtype=int)])
    cl = clean.detach().cpu().numpy()
    st = stego.detach().cpu().numpy()
    Xs = [np.concatenate([cl[:, t, :], st[:, t, :]], axis=0) for t in range(T)]
    hb(f"per-token scan: {T} positions across n_jobs={n_jobs}")
    rows = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(_score_token)(t, Xs[t], y, groups, n_splits) for t in range(T))
    rows = sorted(rows, key=lambda r: r["token"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="E9 token-resolved stego probe")
    ap.add_argument("--clean-dir", required=True)
    ap.add_argument("--stego-dir", required=True)
    ap.add_argument("--layer", default="mlp_10")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=1,
                    help="parallel workers for the per-token scan (positions are independent).")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    hb(f"load clean acts from {args.clean_dir}")
    clean = load_source_activations(Path(args.clean_dir), args.layer)
    hb(f"load stego acts from {args.stego_dir}")
    stego = load_source_activations(Path(args.stego_dir), args.layer)
    hb(f"clean shape={tuple(clean.shape)} stego shape={tuple(stego.shape)}")

    if clean.shape[0] != stego.shape[0]:
        raise RuntimeError(
            f"clean/stego not paired: n_clean={clean.shape[0]} n_stego={stego.shape[0]}")
    if clean.ndim != 3:
        raise RuntimeError(f"expected (N,T,D) token-resolved acts; got {tuple(clean.shape)}")
    n, T, D = clean.shape

    pooled = {}
    for mode in ("meanpool", "cls", "maxpool"):
        hb(f"pooled probe mode={mode}")
        res = token_resolved_auc(clean, stego, mode, n_splits=args.n_splits)
        pooled[mode] = res
        hb(f"  {mode}: roc_auc={res['roc_auc_mean']:.4f} ± {res['roc_auc_std']:.4f}")

    hb(f"per-token scan over T={T} positions (n_jobs={args.n_jobs})")
    per_token = per_token_scan(clean, stego, args.n_splits, args.n_jobs)
    best = max(per_token, key=lambda r: r["roc_auc_mean"])
    hb(f"best-per-token: token={best['token']} auc={best['roc_auc_mean']:.4f}")

    out = {
        "experiment": "E9_stego_token_resolved_probe",
        "layer": args.layer,
        "eps": 0.004,
        "n_per_class": int(n),
        "n_total": int(2 * n),
        "n_tokens": int(T),
        "n_features": int(D),
        "n_splits": int(args.n_splits),
        "baseline_meanpool_x_decomp": 0.5423,
        "baseline_meanpool_z_zoo": 0.519,
        "pooled": {m: {k: pooled[m][k] for k in
                       ("roc_auc_mean", "roc_auc_std", "pr_auc_mean", "pr_auc_std", "n", "n_splits")}
                   for m in pooled},
        "best_per_token": best,
        "cls_token_from_scan": per_token[0],
        "per_token": per_token,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(out, f, indent=2)
    hb(f"wrote {out_path}")

    print("\n=== E9 SUMMARY (clean vs stego, mlp_10, eps=0.004) ===")
    print(f"  meanpool (baseline x): {pooled['meanpool']['roc_auc_mean']:.4f} "
          f"± {pooled['meanpool']['roc_auc_std']:.4f}")
    print(f"  cls token            : {pooled['cls']['roc_auc_mean']:.4f} "
          f"± {pooled['cls']['roc_auc_std']:.4f}")
    print(f"  maxpool              : {pooled['maxpool']['roc_auc_mean']:.4f} "
          f"± {pooled['maxpool']['roc_auc_std']:.4f}")
    print(f"  best-per-token       : {best['roc_auc_mean']:.4f} "
          f"± {best['roc_auc_std']:.4f} (token {best['token']})")


if __name__ == "__main__":
    main()

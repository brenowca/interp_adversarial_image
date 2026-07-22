"""E3 driver — attack success rates + success-conditioned detection AUC.

Per FGSM ε (reused from the 2026-06-23 corrected-rerun H1 sweep):
  1. Per-example flips: model forward on the saved clean + fgsm image batches
     (``per_example_flips``: clean-correct ∧ attack-wrong).
  2. Per-example out-of-fold detector scores on the SAE z-latents
     (``grouped_cv_scores``: clean vs fgsm, grouped k-fold CV keyed to source image
     — same protocol as the frozen ``grouped_cv_auc``, scores captured instead of
     discarded).
  3. ``success_conditioned_auc``: AUC(clean vs successful-adv) and
     AUC(clean vs unsuccessful-adv) separately, powered iff both subsets have
     n ≥ min_n (I-3 power caveat).

Alignment guards (every ε):
  - clean/fgsm attack batch files pair by name and share identical labels.
  - latent batch labels (clean and fgsm) identical to attack batch labels,
    loaded in the same lexicographic batch order the whole pipeline uses.
  - out-of-fold scores cover every row exactly once, in input order.

Output: outputs/success_conditioned.csv + outputs/metrics.json (with source paths).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from adv_interp.analysis.success_conditioning import (
    per_example_flips,
    success_conditioned_auc,
)
from adv_interp.config import load_config
from adv_interp.detection.scores import grouped_cv_scores
from adv_interp.models.vision_models import load_model

EPS_FLOAT = {
    "0001": 0.001, "0002": 0.002, "0004": 0.004, "0008": 0.008,
    "0012": 0.012, "0016": 0.016, "0024": 0.024, "0032": 0.032,
}


def sorted_batches(d: Path) -> list[Path]:
    """Lexicographic batch order — matches collect_activations/encode_latents."""
    return sorted(d.glob("batch_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))


def load_latents(source_dir: Path, max_batches: int | None):
    files = sorted_batches(source_dir)
    if not files:
        raise RuntimeError(f"No latent batches under {source_dir}")
    if max_batches:
        files = files[:max_batches]
    lat, lbl = [], []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        lat.append(d["latents"].float())
        lbl.append(d["labels"])
    return torch.cat(lat).numpy(), torch.cat(lbl).numpy()


def _load_sae(sae_path: Path, input_dim: int = 768, latent_dim: int = 1024):
    from adv_interp.sae.autoencoder import SparseAutoencoder
    sae = SparseAutoencoder(input_dim=input_dim, latent_dim=latent_dim, sparsity_coeff=0.1)
    sae.load_state_dict(torch.load(sae_path, map_location="cpu", weights_only=True))
    return sae.eval()


@torch.no_grad()
def _pool_z(model, sae, images, layer_key, acts, device):
    """Mean-pooled SAE latents z from a FRESH forward → guaranteed dataset-order alignment
    with the flips (the pre-saved latents/activations are shuffled by train_sae)."""
    model(images.to(device))
    _, latent = sae(acts[layer_key].float().cpu(), return_latent=True)  # (B,197,1024)
    return latent.mean(1).numpy()


def compute_flips_and_z(model, sae, layer_key, acts, attacks_dir: Path, max_batches):
    """Single pass over the attack IMAGES: per-example flips AND per-example z, same order."""
    cfiles = sorted_batches(attacks_dir / "clean")
    ffiles = sorted_batches(attacks_dir / "fgsm")
    if [f.name for f in cfiles] != [f.name for f in ffiles]:
        raise RuntimeError(f"clean/fgsm batch file mismatch under {attacks_dir}")
    if max_batches:
        cfiles, ffiles = cfiles[:max_batches], ffiles[:max_batches]
    device = next(model.parameters()).device
    flips, labels, clean_correct, ZC, ZF = [], [], [], [], []
    for cf, ff in zip(cfiles, ffiles):
        cb = torch.load(cf, map_location="cpu", weights_only=False)
        fb = torch.load(ff, map_location="cpu", weights_only=False)
        if not torch.equal(cb["labels"], fb["labels"]):
            raise RuntimeError(f"label mismatch clean vs fgsm at {cf.name}")
        flips.append(per_example_flips(model, cb["images"], fb["images"], cb["labels"]))
        labels.append(cb["labels"].numpy())
        with torch.no_grad():
            pred = model(cb["images"].to(device)).argmax(1).cpu()
        clean_correct.append((pred == cb["labels"]).numpy())
        ZC.append(_pool_z(model, sae, cb["images"], layer_key, acts, device))
        ZF.append(_pool_z(model, sae, fb["images"], layer_key, acts, device))
    return (np.concatenate(flips), np.concatenate(labels), np.concatenate(clean_correct),
            np.concatenate(ZC), np.concatenate(ZF))


def run_eps(model, sweep_root: Path, eps: str, max_batches, min_n, n_splits,
            sae_layer: str = "encoder.layers.encoder_layer_10.mlp"):
    from adv_interp.models.hooks import register_activation_hooks
    base = sweep_root / eps
    attacks_dir = base / "attacks" / "attacks"
    sae = _load_sae(base / "sae" / "sae" / "sae.pt")

    acts, handles = register_activation_hooks(model, [sae_layer])
    try:
        flips, att_labels, clean_correct, zc, zf = compute_flips_and_z(
            model, sae, sae_layer, acts, attacks_dir, max_batches)
    finally:
        for h in handles:
            h.remove()

    n = len(flips)
    X = np.concatenate([zc, zf], axis=0)
    y = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    groups = np.concatenate([np.arange(n), np.arange(n)])  # clean_i pairs fgsm_i

    oof = grouped_cv_scores(X, y, groups, n_splits=n_splits)
    if len(oof["row_idx"]) != 2 * n or not np.array_equal(
        oof["row_idx"], np.arange(2 * n)
    ):
        raise RuntimeError(f"[{eps}] out-of-fold scores do not cover all rows once")

    flipped_full = np.concatenate([np.zeros(n, dtype=bool), flips])
    res = success_conditioned_auc(
        oof["score"], oof["y_true"], flipped_full, min_n=min_n
    )

    auc_all_oof = float(roc_auc_score(oof["y_true"], oof["score"]))
    canon_path = base / "eval" / "metrics.json"
    canon = None
    if canon_path.exists():
        canon = (
            json.load(canon_path.open()).get("per_family", {})
            .get("fgsm", {}).get("roc_auc_mean")
        )

    row = {
        "eps": eps,
        "eps_float": EPS_FLOAT.get(eps, float("nan")),
        "n_clean": n,
        "n_adv": n,
        "clean_acc": float(clean_correct.mean()),
        "flip_rate": float(flips.mean()),
        "auc_success": res["auc_success"],
        "n_success": res["n_success"],
        "auc_fail": res["auc_fail"],
        "n_fail": res["n_fail"],
        "powered": res["powered"],
        "auc_all_oof": auc_all_oof,
        "auc_canonical_mean": canon,
    }
    sources = {
        "attacks": str(attacks_dir),
        "z_recomputed_from": str(base / "sae" / "sae" / "sae.pt"),  # single-pass, dataset-order
        "canonical_eval": str(canon_path),
    }
    return row, sources


def main() -> None:
    ap = argparse.ArgumentParser(description="E3 success-conditioned detection AUC")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-config", dest="model_config", required=True)
    ap.add_argument("--sweep-root", required=True,
                    help="h1_sweep root with <eps>/{attacks,sae}/ subdirs")
    ap.add_argument("--eps", nargs="+", default=["0002", "0004", "0008", "0012"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-batches", type=int, default=None,
                    help="Smoke: limit batch files per side (lexicographic order)")
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--n-splits", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config(args.config, model=args.model_config)
    model = load_model(cfg.model)
    model.eval()

    sweep_root = Path(args.sweep_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, all_sources = [], {}
    for eps in args.eps:
        print(f"=== eps={eps} ===", flush=True)
        row, sources = run_eps(
            model, sweep_root, eps, args.max_batches, args.min_n, args.n_splits
        )
        rows.append(row)
        all_sources[eps] = sources
        print(json.dumps(row), flush=True)

    csv_path = out_dir / "success_conditioned.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    metrics = {
        "protocol": {
            "scores": "detection.scores.grouped_cv_scores (out-of-fold, grouped by source image)",
            "flips": "analysis.success_conditioning.per_example_flips (clean-correct AND attack-wrong)",
            "conditioning": "analysis.success_conditioning.success_conditioned_auc",
            "n_splits": args.n_splits,
            "min_n": args.min_n,
            "max_batches": args.max_batches,
            "rep": "sae_z_latents",
        },
        "rows": rows,
        "sources": all_sources,
    }
    with (out_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Wrote {csv_path} and {out_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()

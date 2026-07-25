#!/usr/bin/env python3
"""Stage 5 — ⊥/∥ (j-space) decomposition of the FLOOR displacement → perp_parallel.json.

Secondary axis of the experiment: of the (small, by construction) displacement the
minimal-displacement attack needs, how much lives in the functional subspace the
classifier reads (row space of J = ∂logits/∂x) versus its orthogonal complement,
and where the detector's signal lives.

Reuses the tested pieces rather than reimplementing:
  * ``cli.compute_jacobian.head_input_reps`` / ``local_jacobian`` (E12b recipe),
  * ``analysis.jspace.decompose`` / ``projection_ablation`` (grouped-CV inside).

Two regimes, same as E12:
  * **E12a (exact)** at the head-input rep, J = head weight W — global projector,
    all floor images.
  * **E12b (local)** at the probed mlp layer, J evaluated per example at the clean
    activation — per-example projector, capped at ``--e12b-max-images``.

Restricted to the FLOOR SET (images the attack actually flipped), because that is
the object the experiment is about.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from adv_interp.analysis.jspace import decompose, projection_ablation
from adv_interp.cli.compute_jacobian import _load_variant, head_input_reps, local_jacobian
from adv_interp.config import load_config
from adv_interp.detection.evaluation import grouped_cv_auc
from adv_interp.models.vision_models import load_model


def _energy(dx_par: np.ndarray, dx_perp: np.ndarray, dx: np.ndarray) -> dict:
    n_par = np.linalg.norm(dx_par, axis=1)
    n_perp = np.linalg.norm(dx_perp, axis=1)
    n_tot = np.linalg.norm(dx, axis=1)
    frac_par = (n_par ** 2) / np.clip(n_tot ** 2, 1e-12, None)
    return {
        "mean_frac_energy_par": float(np.mean(frac_par)),
        "mean_frac_energy_perp": float(np.mean(1.0 - frac_par)),
        "mean_norm_par": float(np.mean(n_par)),
        "mean_norm_perp": float(np.mean(n_perp)),
        "mean_norm_total": float(np.mean(n_tot)),
        "n": int(dx.shape[0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-config", dest="model_config", required=True)
    ap.add_argument("--attacks-dir", required=True, help="dir with clean/ and <variant>/")
    ap.add_argument("--variant", default="cw_mindisp")
    ap.add_argument("--records", required=True, help="attack_records.csv (success column)")
    ap.add_argument("--clean-preds", default=None,
                    help="clean_predictions.csv — restricts the floor set to images the "
                         "model classified correctly when clean (an already-misclassified "
                         "image 'succeeds' at zero displacement and is not an attack)")
    ap.add_argument("--target-layer", default="encoder.layers.encoder_layer_10.mlp")
    ap.add_argument("--e12b-max-images", type=int, default=256)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    recs = list(csv.DictReader(open(args.records)))
    success = np.array([int(r["success"]) == 1 for r in recs], dtype=bool)
    # Both this file and attack_records.csv enumerate the attack-image dirs with
    # sorted(glob), so their row orders coincide (unlike the ACTIVATION dirs, which
    # collect_activations renumbers — see analyze.py:rec_index_of_activation_rows).
    if args.clean_preds:
        cp = list(csv.DictReader(open(args.clean_preds)))
        if [int(r["label"]) for r in cp] != [int(r["label"]) for r in recs]:
            raise RuntimeError("clean_predictions is not in attack_records row order")
        clean_correct = np.array([int(r["clean_correct"]) == 1 for r in cp], dtype=bool)
        success = success & clean_correct

    cfg = load_config(args.config, model=args.model_config)
    wrapper = load_model(cfg.model)
    wrapper.eval()
    device = next(wrapper.parameters()).device

    root = Path(args.attacks_dir)
    clean_imgs, _ = _load_variant(root / "clean", None)
    adv_imgs, _ = _load_variant(root / args.variant, None)
    n = min(len(clean_imgs), len(adv_imgs))
    if len(success) != n:
        raise RuntimeError(f"records rows ({len(success)}) != images ({n})")
    idx = np.flatnonzero(success)
    print(f"floor set: {idx.size}/{n} images (attack succeeded)", flush=True)
    if idx.size < 10:
        raise RuntimeError("floor set too small for a decomposition")

    clean_f = clean_imgs[torch.as_tensor(idx)]
    adv_f = adv_imgs[torch.as_tensor(idx)]
    m = idx.size

    results = {
        "floor_set": {
            "n_total": int(n),
            "n_floor": int(m),
            "definition": "images with >=1 successful step in the c search (top-1 flipped)"
                          + (" AND classified correctly when clean" if args.clean_preds else ""),
            "conditioned_on_clean_correct": bool(args.clean_preds),
        },
        "variant": args.variant,
        "target_layer_e12b": args.target_layer,
    }

    # ---------------- E12a: exact J = W at the head-input rep ----------------
    W = wrapper.model.heads.head.weight.detach().cpu().numpy()  # (10, 768)
    rep_c = head_input_reps(wrapper, clean_f, device).numpy()
    rep_a = head_input_reps(wrapper, adv_f, device).numpy()
    dx_head = rep_a - rep_c
    par, perp = decompose(dx_head, W)
    X = np.concatenate([rep_c, rep_a], 0)
    y = np.concatenate([np.zeros(m), np.ones(m)])
    g = np.concatenate([np.arange(m), np.arange(m)])
    results["e12a_head_rep"] = {
        "J_shape": list(W.shape),
        "displacement": _energy(par, perp, dx_head),
        "projection_ablation": projection_ablation(X, y, g, W),
    }
    print("E12a:", json.dumps(results["e12a_head_rep"], indent=2), flush=True)

    # ---------------- E12b: local per-example J at the probed mlp layer ----------------
    k = min(args.e12b_max_images, m)
    Js, xs_c, xs_a = [], [], []
    for i in range(k):
        J_i, x_c = local_jacobian(wrapper, clean_f[i], args.target_layer, device)
        _, x_a = local_jacobian(wrapper, adv_f[i], args.target_layer, device)
        Js.append(J_i)
        xs_c.append(x_c)
        xs_a.append(x_a)
        if (i + 1) % 32 == 0:
            print(f"  local jacobians {i+1}/{k}", flush=True)
    xs_c = np.stack(xs_c, 0)
    xs_a = np.stack(xs_a, 0)
    dx_mlp = xs_a - xs_c

    # per-example projector P_i (from the CLEAN point), applied to both rows of image i
    par_rows_c, perp_rows_c, par_rows_a, perp_rows_a = [], [], [], []
    dpar, dperp = [], []
    for i in range(k):
        pc, qc = decompose(xs_c[i:i + 1], Js[i])
        pa, qa = decompose(xs_a[i:i + 1], Js[i])
        pd, qd = decompose(dx_mlp[i:i + 1], Js[i])
        par_rows_c.append(pc[0]); perp_rows_c.append(qc[0])
        par_rows_a.append(pa[0]); perp_rows_a.append(qa[0])
        dpar.append(pd[0]); dperp.append(qd[0])
    dpar, dperp = np.stack(dpar, 0), np.stack(dperp, 0)

    Xf = np.concatenate([xs_c, xs_a], 0)
    Xpar = np.concatenate([np.stack(par_rows_c, 0), np.stack(par_rows_a, 0)], 0)
    Xperp = np.concatenate([np.stack(perp_rows_c, 0), np.stack(perp_rows_a, 0)], 0)
    yk = np.concatenate([np.zeros(k), np.ones(k)])
    gk = np.concatenate([np.arange(k), np.arange(k)])
    results["e12b_local_mlp"] = {
        "J_shape": list(Js[0].shape),
        "n_images": int(k),
        "displacement": _energy(dpar, dperp, dx_mlp),
        "projection_ablation": {
            "auc_full": grouped_cv_auc(Xf, yk, gk)["roc_auc_mean"],
            "auc_perp": grouped_cv_auc(Xperp, yk, gk)["roc_auc_mean"],
            "auc_par": grouped_cv_auc(Xpar, yk, gk)["roc_auc_mean"],
            "note": "per-example projector P_i from the clean-point Jacobian; "
                    "n is capped by --e12b-max-images, so these AUCs are noisier "
                    "than the E12a ones",
        },
    }
    print("E12b:", json.dumps(results["e12b_local_mlp"], indent=2), flush=True)

    # comparison anchors (E12a on FGSM ε=0.004, 2026-07-21_jacobian, n=1600)
    results["anchors_fgsm_eps0004_e12a"] = {
        "source": "experiments/2026-07-21_jacobian/outputs/e12a_full/jacobian_metrics.json",
        "mean_frac_energy_perp": 0.877479079504087,
        "auc_full": 0.9679433593750002,
        "auc_perp": 0.9667148437499999,
        "auc_par": 0.6939648437500001,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()

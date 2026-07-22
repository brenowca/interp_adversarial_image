#!/usr/bin/env python3
"""E5 — the title figure: score↔‖Δx‖ collapse test (EXPERIMENT_PLAN_ATTACKS.md §E5).

NOT a correlation test. The question is COLLAPSE: at EQUAL activation displacement
‖Δx‖, do benign and adversarial examples get the SAME detector score? If the family
curves lie on one family-blind curve → the detector reads magnitude, not
adversarialness (the thesis). E1 (2026-07-22_h2-matched-dx) made this testable by
matching the four benign families' ‖Δx‖ to FGSM's (≈2.0 at mlp_10); before, benigns
sat at 0.19–0.59 vs FGSM 2.0 and the supports never overlapped.

Method (ONE detector — the key requirement):
  * Train ONE clean-vs-fgsm logistic detector on mean-pooled SAE latents z
    (standardized), scored by held-out grouped k-fold CV via
    ``adv_interp.detection.scores.grouped_cv_scores`` (source-keyed folds: clean_i /
    fgsm_i share a group id, so no image leaks across folds).
  * Benigns are scored OUT-OF-SAMPLE by the SAME clean-vs-fgsm detector: the grouped
    folds are replicated (GroupKFold is deterministic given the groups), and each
    benign example is scored by the fold-model that HELD OUT its source image. So
    every example (clean, fgsm, each benign) is scored exactly once by a clean-vs-fgsm
    model that never saw its source. Benigns never enter the detector's training.
  * The replicated fold loop's clean/fgsm test scores are cross-checked against
    grouped_cv_scores (alignment guard) — they must be identical to float precision.
  * Each perturbed example's score is paired with its per-example ‖Δx‖ (from
    displacement.csv, filtered to the probed layer) by source_idx. Pool fgsm + 4
    benigns → the (dx_norm, score, family) table → collapse_test / plot_collapse.

Reuses ONLY on-disk E1 artifacts (SAE latents + displacement.csv). No model, no GPU,
no re-attack, no SAE retrain. CPU-only. Estimators imported unmodified from src.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from adv_interp.analysis.collapse_test import collapse_test, plot_collapse
from adv_interp.detection.scores import grouped_cv_scores

# Perturbed families pooled onto the E5 curve. FGSM is the only adversarial family;
# the four benigns are non-adversarial controls matched on ‖Δx‖. Clean (‖Δx‖≈0) is
# NOT on the curve — the curve is over perturbed examples.
FAMILIES = [
    "fgsm",
    "benign_gaussian_noise",
    "benign_gaussian_blur",
    "benign_jpeg_compression",
    "benign_random_dropout",
]
BENIGN = [f for f in FAMILIES if f != "fgsm"]

# Matched-‖Δx‖ evaluation band around FGSM's mean displacement (~2.0). The per-family
# mean score inside this band is the "same score at matched ‖Δx‖" statement.
MATCHED_LO, MATCHED_HI = 1.8, 2.2


def hb(msg: str) -> None:
    print(f"===[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_latents(latents_dir: Path, name: str):
    """Load per-image mean-pooled SAE latents z as (N, D) for one source folder."""
    p = latents_dir / name / "latents_all.pt"
    d = torch.load(p, map_location="cpu", weights_only=False)
    # float64 to MATCH grouped_cv_scores' internal upcast (np.asarray(X, float64)) — a
    # float32 vs float64 mismatch makes lbfgs converge to slightly different models
    # (~0.05 per-example proba) and breaks the fold-replication alignment guard.
    X = d["latents"].numpy().astype(np.float64)
    lbl = d["labels"].numpy() if "labels" in d else None
    return X, lbl


def load_dx(disp_csv: Path, layer: str):
    """displacement.csv → {family: {source_idx: dx_norm}} filtered to ``layer``."""
    dx = collections.defaultdict(dict)
    with disp_csv.open() as f:
        for r in csv.DictReader(f):
            if r["layer"] == layer:
                dx[r["family"]][int(r["source_idx"])] = float(r["dx_norm"])
    return dx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--latents-dir", required=True,
                    help="lat_<layer>/latents/ with per-source subfolders (clean/, fgsm/, benign_*/).")
    ap.add_argument("--displacement-csv", required=True,
                    help="E1 outputs/displacement.csv (per-example ‖Δx‖).")
    ap.add_argument("--layer", default="mlp_10")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--out", required=True, help="Output dir.")
    args = ap.parse_args()

    latents_dir = Path(args.latents_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- load latents (clean + all families) ----
    hb(f"loading latents from {latents_dir}")
    clean_X, clean_lbl = load_latents(latents_dir, "clean")
    n_clean = len(clean_X)
    fam_X, fam_lbl = {}, {}
    for f in FAMILIES:
        fam_X[f], fam_lbl[f] = load_latents(latents_dir, f)
        if len(fam_X[f]) != n_clean:
            raise RuntimeError(f"{f} n={len(fam_X[f])} != clean n={n_clean} (pairing broken)")
    hb(f"loaded clean n={n_clean}, D={clean_X.shape[1]}; families={FAMILIES}")

    # Alignment guard (labels): clean/fgsm/benign are the SAME source images in the
    # same order — the true class label is identical row-for-row across families.
    label_alignment_ok = True
    if clean_lbl is not None:
        for f in FAMILIES:
            if fam_lbl[f] is not None and not np.array_equal(clean_lbl, fam_lbl[f]):
                label_alignment_ok = False
    hb(f"label_alignment_ok={label_alignment_ok}")

    # ---- ONE detector: clean vs fgsm, held-out grouped-CV scores ----
    fgsm_X = fam_X["fgsm"]
    X_cf = np.concatenate([clean_X, fgsm_X], axis=0)
    y_cf = np.concatenate([np.zeros(n_clean), np.ones(len(fgsm_X))]).astype(int)
    groups_cf = np.concatenate([np.arange(n_clean), np.arange(len(fgsm_X))])
    hb("scoring clean+fgsm via grouped_cv_scores (the single clean-vs-fgsm detector)")
    res = grouped_cv_scores(X_cf, y_cf, groups_cf, n_splits=args.n_splits,
                            standardize=True, max_iter=1000)

    fgsm_score, clean_score = {}, {}
    for i in range(len(res["score"])):
        src, sc, yt = int(res["source_idx"][i]), float(res["score"][i]), int(res["y_true"][i])
        (fgsm_score if yt == 1 else clean_score)[src] = sc

    # single-detector held-out AUC (clean vs fgsm) — cross-check vs E1 z fgsm AUC 0.933
    single_auc = float(roc_auc_score(res["y_true"], res["score"]))
    hb(f"single clean-vs-fgsm detector held-out AUC(z)={single_auc:.4f}")

    # ---- score benigns OUT-OF-SAMPLE with the SAME detector, held out by source ----
    # Replicate the identical GroupKFold on clean+fgsm; per fold, fit scaler+logistic
    # on the train rows (matching grouped_cv_scores exactly) and score every benign
    # whose source_idx was HELD OUT in that fold. Each benign scored exactly once.
    hb("scoring benigns out-of-sample (held-out by source) with the clean-vs-fgsm detector")
    gkf = GroupKFold(n_splits=max(2, min(args.n_splits, len(np.unique(groups_cf)))))
    benign_score = {f: {} for f in BENIGN}
    cf_check = {}  # row_idx -> held-out score, to verify fold replication == grouped_cv_scores
    for tr, te in gkf.split(X_cf, y_cf, groups_cf):
        if len(np.unique(y_cf[tr])) < 2:
            continue
        scaler = StandardScaler().fit(X_cf[tr])
        clf = LogisticRegression(max_iter=1000).fit(scaler.transform(X_cf[tr]), y_cf[tr])
        test_sources = set(int(g) for g in groups_cf[te])
        proba_te = clf.predict_proba(scaler.transform(X_cf[te]))[:, 1]
        for local, r in enumerate(te):
            cf_check[int(r)] = float(proba_te[local])
        for f in BENIGN:
            bX = fam_X[f]
            idx = [s for s in range(len(bX)) if s in test_sources]
            if idx:
                p = clf.predict_proba(scaler.transform(bX[idx]))[:, 1]
                for s, ps in zip(idx, p):
                    benign_score[f][s] = float(ps)

    # alignment guard: replicated folds must reproduce grouped_cv_scores exactly
    max_mismatch = 0.0
    for i in range(len(res["row_idx"])):
        r = int(res["row_idx"][i])
        if r in cf_check:
            max_mismatch = max(max_mismatch, abs(cf_check[r] - float(res["score"][i])))
    fold_replication_ok = max_mismatch < 1e-6
    hb(f"fold_replication max|Δ|={max_mismatch:.2e} ok={fold_replication_ok}")
    if not fold_replication_ok:
        raise RuntimeError(f"benign fold replication diverged from grouped_cv_scores "
                           f"(max|Δ|={max_mismatch:.2e}); benign scores not comparable")

    # ---- pair scores with per-example ‖Δx‖, pool perturbed families ----
    dx_map = load_dx(Path(args.displacement_csv), args.layer)
    scores_by_family = {"fgsm": fgsm_score, **benign_score}
    dx_all, score_all, fam_all, src_all = [], [], [], []
    table_rows = []
    for f in FAMILIES:
        sc, dxf = scores_by_family[f], dx_map.get(f, {})
        common = sorted(set(sc) & set(dxf))
        for s in common:
            dx_all.append(dxf[s]); score_all.append(sc[s]); fam_all.append(f); src_all.append(s)
            table_rows.append({"source_idx": s, "family": f, "layer": args.layer,
                               "dx_norm": dxf[s], "score": sc[s]})
    dx_all = np.asarray(dx_all); score_all = np.asarray(score_all); fam_all = np.asarray(fam_all)
    hb(f"pooled n={len(dx_all)} over families "
       f"{ {f: int((fam_all==f).sum()) for f in FAMILIES} }")

    # ---- collapse test + figure ----
    hb("collapse_test + plot_collapse")
    fig_path = out / f"collapse_e5_{args.layer}.png"
    verdict = plot_collapse(dx_all, score_all, fam_all, fig_path)  # returns collapse_test dict
    hb(f"verdict: family_adds_power={verdict['family_adds_power']} "
       f"p={verdict['p_value']:.3g} Δr²={verdict['delta_r2']:.4f} F={verdict['f_stat']:.3g}")

    # ---- per-family summaries ----
    def fam_stats(mask_band: bool):
        d = {}
        for f in FAMILIES:
            m = fam_all == f
            if mask_band:
                m = m & (dx_all >= MATCHED_LO) & (dx_all <= MATCHED_HI)
            if m.sum() == 0:
                d[f] = {"n": 0, "mean_score": None, "mean_dx": None}
            else:
                d[f] = {"n": int(m.sum()),
                        "mean_score": round(float(score_all[m].mean()), 4),
                        "std_score": round(float(score_all[m].std()), 4),
                        "mean_dx": round(float(dx_all[m].mean()), 4)}
        return d

    per_family_all = fam_stats(mask_band=False)
    per_family_band = fam_stats(mask_band=True)
    clean_mean_score = round(float(np.mean(list(clean_score.values()))), 4)

    # write the pooled table (the plotted object)
    table_csv = out / "collapse_table.csv"
    with table_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source_idx", "family", "layer", "dx_norm", "score"])
        w.writeheader(); w.writerows(table_rows)

    metrics = {
        "experiment": "E5_collapse",
        "plan_ref": "EXPERIMENT_PLAN_ATTACKS.md §E5",
        "layer": args.layer,
        "n_per_family": {f: int((fam_all == f).sum()) for f in FAMILIES},
        "detector": {
            "kind": "single clean-vs-fgsm logistic on mean-pooled SAE latents z",
            "single_detector_holdout_auc_z": round(single_auc, 4),
            "benign_scoring": "out-of-sample, held-out by source, same clean-vs-fgsm detector",
        },
        "sanity": {
            "label_alignment_ok": bool(label_alignment_ok),
            "fold_replication_ok": bool(fold_replication_ok),
            "fold_replication_max_abs_diff": max_mismatch,
            "clean_mean_score": clean_mean_score,
        },
        "collapse_test": {
            "family_adds_power": bool(verdict["family_adds_power"]),
            "p_value": verdict["p_value"],
            "delta_r2": verdict["delta_r2"],
            "f_stat": verdict["f_stat"],
            "n": verdict["n"],
            "reading": ("families separate beyond ‖Δx‖ — collapse NOT supported at this layer"
                        if verdict["family_adds_power"]
                        else "collapse: one family-blind curve — thesis supported at this layer"),
        },
        "per_family_score": {
            "all_dx": per_family_all,
            f"matched_band_[{MATCHED_LO},{MATCHED_HI}]": per_family_band,
        },
        "figure": str(fig_path),
        "table_csv": str(table_csv),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    hb(f"DONE — wrote {out/'metrics.json'}, {table_csv}, {fig_path} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P8 — EXPLORATORY (no gate; Breno 2026-10-28): per-image decomposition of the probe-score
change, cells x and z, clean-correct images, seeds 42–46.

    Δs = s(x′) − s(x) = (w/σ)·Δf = ‖w/σ‖ · ‖Δf‖ · cos θ

with s = w·((f − μ)/σ) + b the fold probe that attacked the image, f the cell's feature
(x = mean-pooled mlp_10 activations; z = mean-pooled per-token SAE latents, Δz = z(x′) − z(x)).
Computed for the adaptive set and for the P7 APGD-CE set on the same images.

Also (mechanical, per seed × fold probe): how concentrated w/σ is — share of ‖w/σ‖² in its
top 1/10/50 dimensions, median σ of the top-10 dimensions vs all, and dimensions with σ < 1e-4
(near-constant features in the train fold inflate w/σ and shrink cos θ's scale).

Sanity: the adaptive Δs from the factors equals s_adv − s_clean of per_example.csv (max |Δ|).
Writes outputs/diag/score_decomposition.json and adds the factor columns to
outputs/diag/diag_per_example.csv (joined on cell, seed, source_pos).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

EXP = Path(__file__).resolve().parent
P7 = EXP.parents[1] / "experiments/2026-10-19_apgd-p7/outputs/runs"
SEEDS = (42, 43, 44, 45, 46)


def run_dir(seed: int) -> Path:
    return EXP / ("outputs/pilot/seed42" if seed == 42 else f"outputs/runs/seed{seed}")


def stats(v: np.ndarray) -> dict:
    q = np.quantile(v, [0.25, 0.5, 0.75])
    return {"median": float(q[1]), "q25": float(q[0]), "q75": float(q[2]), "iqr": float(q[2] - q[0])}


def main() -> None:
    out = {"exploratory": True, "filter": "clean_correct", "eps": 0.004,
           "identity": "ds = norm_w_over_sigma * norm_df * cos_theta", "cells": {}}
    cols = {}  # (cell, seed, pos) -> extra columns
    for cell in ("x", "z"):
        pooled = {k: [] for k in ("w", "df_ad", "cos_ad", "ds_ad", "df_7", "cos_7", "ds_7")}
        per_seed, max_err = {}, 0.0
        for seed in SEEDS:
            d = run_dir(seed) / f"cell_{cell}_eps0.004"
            ex = [r for r in csv.DictReader((d / "per_example.csv").open()) if r["clean_correct"] == "True"]
            pos = np.array([int(r["source_pos"]) for r in ex])
            folds = np.array([int(r["fold"]) for r in ex])
            ds_csv = np.array([float(r["s_adv"]) - float(r["s_clean"]) for r in ex])
            F = torch.load(d / "feats.pt", weights_only=False)
            idx = {p: i for i, p in enumerate(F["source_pos"].tolist())}
            sel = np.array([idx[p] for p in pos])
            df_ad = F[f"{cell}_adv"].numpy()[sel].astype(np.float64) - F[f"{cell}_clean"].numpy()[sel].astype(np.float64)
            R7 = torch.load(P7 / f"seed{seed}" / "arm_L2" / "reps_mlp_10.pt", weights_only=False)
            assert np.array_equal(R7["labels"]["clean"][pos], np.array([int(r["label"]) for r in ex]))
            df_7 = R7[cell]["apgd"][pos].astype(np.float64) - R7[cell]["clean"][pos].astype(np.float64)
            P = torch.load(run_dir(seed) / "probes" / f"probes_{cell}.pt", weights_only=False)
            wt = (P["coef"].double() / P["scale"].double()).numpy()[folds]       # w/σ per image
            nw = np.linalg.norm(wt, axis=1)
            fac = {}
            for tag, df in (("ad", df_ad), ("7", df_7)):
                ndf = np.linalg.norm(df, axis=1)
                ds = (wt * df).sum(1)
                cos = ds / (nw * ndf + 1e-12)
                fac[tag] = (ndf, cos, ds)
            max_err = max(max_err, float(np.abs(fac["ad"][2] - ds_csv).max()))
            for k, v in (("w", nw), ("df_ad", fac["ad"][0]), ("cos_ad", fac["ad"][1]), ("ds_ad", fac["ad"][2]),
                         ("df_7", fac["7"][0]), ("cos_7", fac["7"][1]), ("ds_7", fac["7"][2])):
                pooled[k].append(v)
            per_seed[str(seed)] = {"n": int(len(pos)),
                                   "ds_adaptive_median": float(np.median(fac["ad"][2])),
                                   "ds_apgd_ce_p7_median": float(np.median(fac["7"][2]))}
            for i, p in enumerate(pos):
                cols[(cell, seed, int(p))] = {
                    "norm_w_over_sigma": float(nw[i]),
                    "norm_df_adaptive": float(fac["ad"][0][i]), "ds_adaptive": float(fac["ad"][2][i]),
                    "norm_df_apgd_ce_p7": float(fac["7"][0][i]), "ds_apgd_ce_p7": float(fac["7"][2][i])}
        conc = []
        for seed in SEEDS:
            P = torch.load(run_dir(seed) / "probes" / f"probes_{cell}.pt", weights_only=False)
            sc = P["scale"].double().numpy()
            wt = P["coef"].double().numpy() / sc
            for k in range(len(wt)):
                e2 = wt[k] ** 2
                o = np.argsort(e2)[::-1]
                conc.append({"seed": seed, "fold": k,
                             **{f"share_top{n}": float(e2[o[:n]].sum() / e2.sum()) for n in (1, 10, 50)},
                             "sigma_median_top10": float(np.median(sc[k][o[:10]])),
                             "sigma_median_all": float(np.median(sc[k])),
                             "n_dims_sigma_lt_1e-4": int((sc[k] < 1e-4).sum())})
        P_ = {k: np.concatenate(v) for k, v in pooled.items()}
        out["cells"][cell] = {
            "n_pooled": int(P_["w"].size),
            "norm_w_over_sigma": stats(P_["w"]),
            "adaptive": {"norm_df": stats(P_["df_ad"]), "cos_theta": stats(P_["cos_ad"]), "ds": stats(P_["ds_ad"]),
                         "share_cos_negative": float((P_["cos_ad"] < 0).mean()),
                         "share_ds_negative": float((P_["ds_ad"] < 0).mean())},
            "apgd_ce_p7": {"norm_df": stats(P_["df_7"]), "cos_theta": stats(P_["cos_7"]), "ds": stats(P_["ds_7"]),
                           "share_cos_negative": float((P_["cos_7"] < 0).mean()),
                           "share_ds_negative": float((P_["ds_7"] < 0).mean())},
            "per_seed": per_seed,
            "w_over_sigma_concentration": {
                "per_probe": conc,
                "median_over_probes": {k: float(np.median([c[k] for c in conc]))
                                       for k in ("share_top1", "share_top10", "share_top50", "sigma_median_top10",
                                                 "sigma_median_all", "n_dims_sigma_lt_1e-4")}},
            "sanity_ds_factors_vs_per_example_csv_max_abs": max_err,
        }
        print(f"cell {cell} done (identity error {max_err:.2e})", flush=True)

    diag = EXP / "outputs/diag"
    (diag / "score_decomposition.json").write_text(json.dumps(out, indent=2))
    path = diag / "diag_per_example.csv"
    rows = list(csv.DictReader(path.open()))
    extra = list(next(iter(cols.values())))
    for r in rows:
        r.update(cols[(r["cell"], int(r["seed"]), int(r["source_pos"]))])
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k not in extra] + extra)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {diag / 'score_decomposition.json'} and +{len(extra)} columns in {path.name}")


if __name__ == "__main__":
    main()

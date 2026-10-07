#!/usr/bin/env python3
"""E5 / JOURNAL_V3 P1 — single clean-vs-FGSM detector scored on matched benigns.

Originally the E5 title figure (score↔‖Δx‖ collapse test, EXPERIMENT_PLAN_ATTACKS.md
§E5) at mlp_10 / z / seed 42. Generalized in place (2026-10-07, JOURNAL_V3 P1 step 2)
to any cell ``--layer × --rep {x,z} × --seed × --band {fixed,iqr}``. The E5 behaviour
is the default cell; the pre-generalization driver is reproducible at a48b3fb.

Method (ONE detector — the key requirement):
  * Train ONE clean-vs-fgsm logistic detector on the chosen per-image representation
    (``z`` = mean-pooled SAE latents, ``x`` = mean-pooled raw activations;
    standardized), scored by held-out grouped k-fold CV via
    ``adv_interp.detection.scores.grouped_cv_scores`` (source-keyed folds: clean_i /
    fgsm_i share a group id, so no image leaks across folds).
  * Benigns are scored OUT-OF-SAMPLE by the SAME clean-vs-fgsm detector: the grouped
    folds are replicated (GroupKFold is deterministic given the groups), and each
    benign example is scored by the fold-model that HELD OUT its source image
    (JOURNAL_V3 §1 rule 7). Benigns never enter the detector's training.
  * The replicated fold loop's clean/fgsm test scores are cross-checked against
    grouped_cv_scores (alignment guard) — they must be identical to float precision.
  * Each perturbed example's score is paired with its per-example ‖Δx‖ (displacement
    CSV, filtered to the probed layer) by source_idx; the join is validated by label
    vector whenever the CSV carries labels (JOURNAL_V3 §1 rule 6).

P1 cell statistics (JOURNAL_V3 §3), per benign family, inside the matched band:
  * AUC = P(score_FGSM > score_family), 95% CI by bootstrap over source images,
    permutation null; RNG sequence identical to
    ``experiments/2026-10-07_p1-calibration-cell/calibrate_plot.py`` so the
    calibration cell reproduces bit-for-bit.
  * band ``fixed`` = [--band-lo, --band-hi] (calibration cell: [1.8, 2.2]);
    band ``iqr`` = FGSM's interquartile range of ‖Δx‖ at this layer and seed.
  * verdict: ``insufficient`` if n_family < 100 or n_fgsm < 100 in the band; else
    ``no-premium`` if CI upper ≤ 0.60, ``premium`` if CI lower > 0.60, else
    ``inconclusive``. "Insufficient" is per layer × seed × rep × family (P1 amendment
    2026-10-07, (i)): one family short of n does not void the others.
  * P1 amendment (iii): a ``z`` cell whose SAE fails health (FVE < 0.9 or dead > 0.30)
    has verdict ``invalid-SAE``; ``z`` is gated at mlp_10 only (other layers
    exploratory). ``x`` is gated at every layer. Numbers are still computed and
    reported. Seed aggregation and consistency (amendment (ii)) live in
    ``experiments/2026-10-07_p1-single-detector/p1_aggregate.py``.
  * alarm rate (exploratory): fraction scoring above the threshold that gives 5% FPR
    on held-out clean.

Freeze guard (JOURNAL_V3 §1 rules 1–2): while P1's ``Freeze:`` line is not
``[FROZEN ...]``, scoring is refused for every cell except the calibration cell
(mlp_10, z, seed 42, fixed [1.8, 2.2]). ``--outcome-blind`` (‖Δx‖ distributions and n
per band, no detector) is always allowed.

CPU-only, read-only over on-disk artifacts. Estimators imported unmodified from src.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]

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

# Fixed matched-‖Δx‖ band around FGSM's mean displacement at mlp_10 (~2.0).
MATCHED_LO, MATCHED_HI = 1.8, 2.2

# P1 gate constants (JOURNAL_V3 §3).
P1_THRESHOLD = 0.60
P1_MIN_N = 100
ALARM_FPR = 0.05
SAE_FVE_MIN, SAE_DEAD_MAX = 0.9, 0.30          # P1 amendment (iii)
Z_GATED_LAYERS = ("mlp_10",)                   # P1 amendment (iii)
CALIBRATION_CELL = {"layer": "mlp_10", "rep": "z", "seed": 42,
                    "band": "fixed", "band_lo": MATCHED_LO, "band_hi": MATCHED_HI}

# Default artifact locations per seed (explicit flags override).
E1 = REPO_ROOT / "experiments/2026-07-22_h2-matched-dx/outputs"
MULTISEED = REPO_ROOT / "experiments/2026-07-23_h2-matched-dx-multiseed/outputs/runs"
P1_RUNS = REPO_ROOT / "experiments/2026-10-07_p1-single-detector/outputs/runs"


def default_paths(seed: int, layer: str) -> dict:
    """seed 42: E1 latents/SAEs/‖Δx‖ (the published cell) + x from the P1 regeneration
    on poti (benigns bit-exact vs E1). Seeds 43–46: P1 regeneration (x, z, ‖Δx‖) +
    multiseed SAEs."""
    if seed == 42:
        return {"latents_dir": E1 / f"runs/lat_{layer}/latents",
                "reps_pt": P1_RUNS / f"seed42/reps_{layer}.pt",
                "displacement_csv": E1 / "displacement.csv",
                "sae_health": E1 / f"runs/sae_{layer}/sae/sae_health.json"}
    return {"latents_dir": None,
            "reps_pt": P1_RUNS / f"seed{seed}/reps_{layer}.pt",
            "displacement_csv": P1_RUNS / f"seed{seed}/displacement.csv",
            "sae_health": MULTISEED / f"seed{seed}/work/sae_{layer}/sae/sae_health.json"}


def hb(msg: str) -> None:
    print(f"===[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def p1_freeze_line(journal: Path) -> str:
    """The ``**Freeze:`` line of JOURNAL_V3 §3 (P1)."""
    in_p1 = False
    for line in journal.read_text().splitlines():
        if line.startswith("## "):
            in_p1 = line.startswith("## 3. P1")
        elif in_p1 and line.startswith("**Freeze:"):
            return line.strip()
    raise RuntimeError(f"no P1 Freeze line found in {journal}")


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


def load_reps(reps_pt: Path, rep: str):
    """reduce_acts.py cache → ({family: X float64}, {family: labels})."""
    d = torch.load(reps_pt, map_location="cpu", weights_only=False)
    if d[rep] is None:
        raise RuntimeError(f"{reps_pt} has no '{rep}' (reduce_acts run without SAE?)")
    X = {f: np.asarray(v, dtype=np.float64) for f, v in d[rep].items()}
    return X, {f: np.asarray(v) for f, v in d["labels"].items()}


def load_dx(disp_csv: Path, layer: str):
    """displacement CSV → ({family: {source_idx: dx}}, {family: {source_idx: label}})."""
    dx = collections.defaultdict(dict)
    lbl = collections.defaultdict(dict)
    with disp_csv.open() as f:
        for r in csv.DictReader(f):
            if r["layer"] == layer:
                s = int(r["source_idx"])
                dx[r["family"]][s] = float(r["dx_norm"])
                if r.get("label") not in (None, ""):
                    lbl[r["family"]][s] = int(r["label"])
    return dx, lbl


def band_limits(dx_map: dict, band: str, lo: float, hi: float):
    if band == "fixed":
        return float(lo), float(hi)
    q1, q3 = np.percentile(np.asarray(list(dx_map["fgsm"].values())), [25, 75])
    return float(q1), float(q3)


def _auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    r = pd.Series(np.r_[a, b]).rank().values
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def p1_verdict(n_fam: int, n_fgsm: int, lo_ci: float, hi_ci: float) -> str:
    """Three-band verdict of one cell (JOURNAL_V3 §3), insufficient below P1_MIN_N."""
    if n_fam < P1_MIN_N or n_fgsm < P1_MIN_N:
        return "insufficient"
    if hi_ci <= P1_THRESHOLD:
        return "no-premium"
    if lo_ci > P1_THRESHOLD:
        return "premium"
    return "inconclusive"


def sae_ok(health: dict | None) -> bool | None:
    """P1 amendment (iii) health rule; None when no health record is available."""
    if health is None:
        return None
    return health["fve"] >= SAE_FVE_MIN and health["dead"] <= SAE_DEAD_MAX


def apply_amendment(p1: dict, rep: str, layer: str, health_ok: bool | None) -> dict:
    """P1 amendment (iii), in place on p1_cell_stats output: ``z`` with a failing (or
    unknown) SAE → verdict ``invalid-SAE``; ``gated`` marks cells that enter the gate
    (x: every layer; z: Z_GATED_LAYERS only). The computed numbers are untouched."""
    gated = rep == "x" or layer in Z_GATED_LAYERS
    for r in p1["families"].values():
        if rep == "z" and not health_ok and r["verdict"] != "insufficient":
            r["verdict"] = "invalid-SAE"
        r["gated"] = gated
    p1["sae_ok"] = health_ok
    p1["gated"] = gated
    return p1


def p1_cell_stats(table: pd.DataFrame, lo: float, hi: float, clean_scores,
                  n_boot: int = 1000, rng_seed: int = 0) -> dict:
    """Per benign family in the band: AUC, bootstrap CI over sources, permutation null,
    verdict, alarm rate. The AUC/bootstrap/null code path and RNG consumption order
    mirror calibrate_plot.py exactly (one rng, families in table order, boots then
    perms per family), so the calibration cell reproduces bit-for-bit."""
    band = table[(table.dx_norm >= lo) & (table.dx_norm <= hi)]
    fams = [f for f in table.family.unique() if f != "fgsm"]
    rng = np.random.default_rng(rng_seed)
    fg = band[band.family == "fgsm"]
    srcs = band.source_idx.unique()
    thr = float(np.quantile(np.asarray(clean_scores), 1 - ALARM_FPR))
    out = {"band": [lo, hi], "n_fgsm_in_band": int(len(fg)),
           "alarm_threshold_5pct_fpr_clean": thr,
           "alarm_rate_fgsm_in_band": float((fg.score > thr).mean()) if len(fg) else None,
           "families": {}}
    for f in fams:
        fb = band[band.family == f]
        a0 = _auc(fg.score, fb.score)
        boots = []
        for _ in range(n_boot):
            s = rng.choice(srcs, len(srcs))
            c = pd.Series(s).value_counts()
            w1 = fg.source_idx.map(c).fillna(0).astype(int)
            w2 = fb.source_idx.map(c).fillna(0).astype(int)
            boots.append(_auc(np.repeat(fg.score.values, w1), np.repeat(fb.score.values, w2)))
        pool = np.r_[fg.score.values, fb.score.values]
        nul = []
        for _ in range(n_boot):
            p = rng.permutation(pool)
            nul.append(_auc(p[:len(fg)], p[len(fg):]))
        lo_ci, hi_ci = np.nanpercentile(boots, 2.5), np.nanpercentile(boots, 97.5)
        verdict = p1_verdict(len(fb), len(fg), lo_ci, hi_ci)
        out["families"][f] = {
            "n": int(len(fb)), "auc": float(a0), "lo": float(lo_ci), "hi": float(hi_ci),
            "null5": float(np.percentile(nul, 5)), "null95": float(np.percentile(nul, 95)),
            "verdict": verdict,
            "alarm_rate": float((fb.score > thr).mean()) if len(fb) else None,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", default="mlp_10")
    ap.add_argument("--rep", choices=["x", "z"], default="z")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--band", choices=["fixed", "iqr"], default="fixed")
    ap.add_argument("--band-lo", type=float, default=MATCHED_LO)
    ap.add_argument("--band-hi", type=float, default=MATCHED_HI)
    ap.add_argument("--latents-dir", default=None,
                    help="z from lat_<layer>/latents/<family>/latents_all.pt "
                         "(default for seed 42: E1).")
    ap.add_argument("--reps-pt", default=None,
                    help="reduce_acts.py cache reps_<layer>.pt (x; z for seeds 43–46).")
    ap.add_argument("--displacement-csv", default=None, help="per-example ‖Δx‖ CSV.")
    ap.add_argument("--sae-health", default=None, help="sae_health.json for this layer/seed.")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--outcome-blind", action="store_true",
                    help="‖Δx‖ band diagnostics only (n per band); no detector, no scores.")
    ap.add_argument("--journal", default=str(REPO_ROOT / "JOURNAL_V3.md"))
    ap.add_argument("--out", required=True, help="Output dir.")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dflt = default_paths(args.seed, args.layer)
    disp_csv = Path(args.displacement_csv or dflt["displacement_csv"])
    cell = {"layer": args.layer, "rep": args.rep, "seed": args.seed, "band": args.band,
            "band_lo": args.band_lo, "band_hi": args.band_hi}
    is_calibration = cell == CALIBRATION_CELL

    # ---- ‖Δx‖ + band (outcome-blind) ----
    dx_map, dx_lbl = load_dx(disp_csv, args.layer)
    lo, hi = band_limits(dx_map, args.band, args.band_lo, args.band_hi)
    n_band = {f: int(sum(lo <= v <= hi for v in dx_map.get(f, {}).values())) for f in FAMILIES}
    hb(f"cell={cell} band=[{lo:.4f},{hi:.4f}] n_band={n_band}")

    if args.outcome_blind:
        diag = {"cell": cell, "outcome_blind": True, "displacement_csv": str(disp_csv),
                "band": [lo, hi], "n_band": n_band,
                "insufficient_families": [f for f in FAMILIES if n_band[f] < P1_MIN_N],
                "dx_summary": {f: {k: float(fn(np.asarray(list(dx_map[f].values()))))
                                   for k, fn in (("mean", np.mean), ("median", np.median),
                                                 ("q1", lambda a: np.percentile(a, 25)),
                                                 ("q3", lambda a: np.percentile(a, 75)))}
                               for f in FAMILIES if f in dx_map}}
        (out / "band_diagnostics.json").write_text(json.dumps(diag, indent=2))
        hb(f"outcome-blind DONE → {out / 'band_diagnostics.json'}")
        return

    freeze = p1_freeze_line(Path(args.journal))
    frozen = "[FROZEN" in freeze
    if not (frozen or is_calibration):
        raise SystemExit(f"REFUSED: P1 is not frozen ({freeze!r}); only the calibration "
                         f"cell {CALIBRATION_CELL} or --outcome-blind may run.")

    # ---- load representation (clean + all families) ----
    fam_X, fam_lbl = {}, {}
    if args.rep == "z" and not args.reps_pt and (args.latents_dir or dflt["latents_dir"]):
        src = Path(args.latents_dir or dflt["latents_dir"])
        hb(f"loading z latents from {src}")
        clean_X, clean_lbl = load_latents(src, "clean")
        for f in FAMILIES:
            fam_X[f], fam_lbl[f] = load_latents(src, f)
    else:
        src = Path(args.reps_pt or dflt["reps_pt"])
        hb(f"loading {args.rep} from {src}")
        Xall, Lall = load_reps(src, args.rep)
        clean_X, clean_lbl = Xall["clean"], Lall["clean"]
        for f in FAMILIES:
            fam_X[f], fam_lbl[f] = Xall[f], Lall[f]
    n_clean = len(clean_X)
    for f in FAMILIES:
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
    # Join guard (rule 6): ‖Δx‖ rows ↔ representation rows by label vector.
    dx_label_join_ok = None
    if dx_lbl and clean_lbl is not None:
        dx_label_join_ok = all(
            dx_lbl[f].get(s) == int(clean_lbl[s]) for f in FAMILIES for s in dx_map.get(f, {}))
    hb(f"label_alignment_ok={label_alignment_ok} dx_label_join_ok={dx_label_join_ok}")
    if not label_alignment_ok or dx_label_join_ok is False:
        raise RuntimeError("label-vector alignment failed; refusing to pair rows")

    # ---- ONE detector: clean vs fgsm, held-out grouped-CV scores ----
    from adv_interp.analysis.collapse_test import plot_collapse
    from adv_interp.detection.scores import grouped_cv_scores

    fgsm_X = fam_X["fgsm"]
    X_cf = np.concatenate([clean_X, fgsm_X], axis=0)
    y_cf = np.concatenate([np.zeros(n_clean), np.ones(len(fgsm_X))]).astype(int)
    groups_cf = np.concatenate([np.arange(n_clean), np.arange(len(fgsm_X))])
    hb("scoring clean+fgsm via grouped_cv_scores (the single clean-vs-fgsm detector)")
    res = grouped_cv_scores(X_cf, y_cf, groups_cf, n_splits=args.n_splits,
                            standardize=True, max_iter=1000)

    fgsm_score, clean_score = {}, {}
    for i in range(len(res["score"])):
        s, sc, yt = int(res["source_idx"][i]), float(res["score"][i]), int(res["y_true"][i])
        (fgsm_score if yt == 1 else clean_score)[s] = sc

    single_auc = float(roc_auc_score(res["y_true"], res["score"]))
    hb(f"single clean-vs-fgsm detector held-out AUC({args.rep})={single_auc:.4f}")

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
    scores_by_family = {"fgsm": fgsm_score, **benign_score}
    table_rows = []
    for f in FAMILIES:
        sc, dxf = scores_by_family[f], dx_map.get(f, {})
        for s in sorted(set(sc) & set(dxf)):
            table_rows.append({"source_idx": s, "family": f, "layer": args.layer,
                               "dx_norm": dxf[s], "score": sc[s]})
    table = pd.DataFrame(table_rows, columns=["source_idx", "family", "layer", "dx_norm", "score"])
    dx_all, score_all = table.dx_norm.to_numpy(), table.score.to_numpy()
    fam_all = table.family.to_numpy()
    hb(f"pooled n={len(table)} over families {table.family.value_counts().to_dict()}")

    # ---- collapse test + figure (E5; exploratory) ----
    fig_path = out / f"collapse_e5_{args.layer}.png"
    verdict = plot_collapse(dx_all, score_all, fam_all, fig_path)  # returns collapse_test dict
    hb(f"collapse: family_adds_power={verdict['family_adds_power']} p={verdict['p_value']:.3g}")

    # ---- P1 cell statistics (+ amendment (iii): SAE health, z gated at mlp_10) ----
    sae_health_path = Path(args.sae_health or dflt["sae_health"])
    sae_health = None
    if sae_health_path.exists():
        h = json.loads(sae_health_path.read_text())
        sae_health = {"path": str(sae_health_path),
                      "fve": h["reconstruction_fve"], "dead": h["dead_feature_fraction"],
                      "L0": h["L0_mean"]}
        sae_health["ok"] = sae_ok(sae_health)
    elif args.rep == "z":
        raise RuntimeError(f"rep z needs SAE health (amendment iii); missing {sae_health_path}")
    hb(f"P1 cell stats: band=[{lo:.4f},{hi:.4f}] bootstrap n={args.n_boot} sae={sae_health}")
    p1 = p1_cell_stats(table, lo, hi, list(clean_score.values()), n_boot=args.n_boot)
    apply_amendment(p1, args.rep, args.layer, sae_health["ok"] if sae_health else None)
    for f, r in p1["families"].items():
        hb(f"  {f}: n={r['n']} AUC={r['auc']:.4f} [{r['lo']:.4f},{r['hi']:.4f}] "
           f"→ {r['verdict']} gated={r['gated']} alarm={r['alarm_rate']}")

    # ---- per-family summaries (E5) ----
    def fam_stats(mask_band: bool):
        d = {}
        for f in FAMILIES:
            m = fam_all == f
            if mask_band:
                m = m & (dx_all >= lo) & (dx_all <= hi)
            if m.sum() == 0:
                d[f] = {"n": 0, "mean_score": None, "mean_dx": None}
            else:
                d[f] = {"n": int(m.sum()),
                        "mean_score": round(float(score_all[m].mean()), 4),
                        "std_score": round(float(score_all[m].std()), 4),
                        "mean_dx": round(float(dx_all[m].mean()), 4)}
        return d

    table_csv = out / "collapse_table.csv"
    table.to_csv(table_csv, index=False)
    with (out / "p1_cell.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["layer", "seed", "rep", "family", "band_lo", "band_hi", "n_band",
                    "n_fgsm_band", "auc", "ci_lo", "ci_hi", "verdict", "gated", "sae_ok",
                    "alarm_rate", "alarm_rate_fgsm"])
        for f, r in p1["families"].items():
            w.writerow([args.layer, args.seed, args.rep, f, lo, hi, r["n"], p1["n_fgsm_in_band"],
                        r["auc"], r["lo"], r["hi"], r["verdict"], r["gated"], p1["sae_ok"],
                        r["alarm_rate"], p1["alarm_rate_fgsm_in_band"]])

    metrics = {
        "experiment": "P1_single_detector_cell" if not is_calibration else "P1_calibration_cell",
        "plan_ref": "JOURNAL_V3.md §3 (P1); EXPERIMENT_PLAN_ATTACKS.md §E5",
        "cell": cell,
        "is_calibration_cell": is_calibration,
        "p1_freeze_line": freeze,
        "layer": args.layer,
        "inputs": {"representation_source": str(src), "displacement_csv": str(disp_csv)},
        "n_per_family": table.family.value_counts().to_dict(),
        "detector": {
            "kind": f"single clean-vs-fgsm logistic on mean-pooled {args.rep}",
            "single_detector_holdout_auc": round(single_auc, 4),
            "benign_scoring": "out-of-sample, held-out by source, same clean-vs-fgsm detector",
        },
        "sanity": {
            "label_alignment_ok": bool(label_alignment_ok),
            "dx_label_join_ok": dx_label_join_ok,
            "fold_replication_ok": bool(fold_replication_ok),
            "fold_replication_max_abs_diff": max_mismatch,
            "clean_mean_score": round(float(np.mean(list(clean_score.values()))), 4),
            "sae_health": sae_health,
        },
        "p1": p1,
        "exploratory": {
            "note": "alarm rates, collapse test and per-family score summaries are "
                    "exploratory (not gated)",
            "collapse_test": {
                "family_adds_power": bool(verdict["family_adds_power"]),
                "p_value": verdict["p_value"],
                "delta_r2": verdict["delta_r2"],
                "f_stat": verdict["f_stat"],
                "n": verdict["n"],
            },
            "per_family_score": {"all_dx": fam_stats(False), "band": fam_stats(True)},
        },
        "figure": str(fig_path),
        "table_csv": str(table_csv),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    hb(f"DONE — wrote {out / 'metrics.json'}, p1_cell.csv, {table_csv} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

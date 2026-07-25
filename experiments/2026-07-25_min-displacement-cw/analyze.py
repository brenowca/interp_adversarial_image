#!/usr/bin/env python3
"""Stage 6 — assemble the citable artifacts of 2026-07-25_min-displacement-cw.

Everything quantitative here is read from files produced by the canonical CLIs:
  * ‖Δx‖  ← cli/compute_displacement (SAE-independent, mean-pooled, paired)
  * AUC   ← detection/evaluation.grouped_cv_auc (the single source of truth)
  * ASR   ← cli/compute_asr
  * SAE health ← the reused SAEs' sae_health.json (reported, never relaxed)

Writes:
  min_displacement_floor.csv   per-image floor (mlp_10 + mlp_11), c, success, L2, margin
  floor_summary.json           n / ASR / median / IQR / fraction ≤ benign scale + anchors
  detection_auc.json           AUC(x), AUC(z) @ mlp_10 & mlp_11 on the floor set vs clean
  sanity.json                  the CLAUDE.md §5 checks

The floor is an UPPER BOUND on the true minimal displacement: a successful attack was
found there, so the minimum is ≤ it. Nothing here licenses "impossible below X".
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from adv_interp.detection.evaluation import grouped_cv_auc

# Pre-registered comparison anchors, each with the file it came from.
ANCHORS = {
    "benign_scale_threshold_dx": {
        "value": 0.30,
        "rationale": "pre-registered: jpeg matched-L2 ‖Δx‖ @ mlp_10 = 0.2836",
    },
    "jpeg_matched_l2_dx_mlp10": {
        "value": 0.2836050421046093,
        "source": "experiments/2026-07-23_jpeg-matched-l2-dx/outputs/displacement_summary.json",
    },
    "stego_dx_mlp10": {
        "value": 0.08972941535233986,
        "source": "experiments/2026-07-23_jpeg-matched-l2-dx/outputs/displacement_summary.json",
    },
    "cw_input_l2_dx_mlp10": {
        "value": 1.8109355782158674,
        "source": "experiments/2026-07-21_cw-attack/outputs/full/displacement_summary.json",
    },
    "fgsm_eps0004_dx_mlp10": {
        "value": 2.0011,
        "source": "experiments/2026-07-22_h2-matched-dx/outputs/h2_matched_dx_summary.json"
                  " (realized_mean_dx_mlp10.fgsm)",
    },
    "cw_input_l2_pixel_mean": {
        "value": 1.1209843372883055,
        "source": "experiments/2026-07-21_cw-attack/outputs/full/cw_input_l2.json",
    },
}


def read_dx(csv_path: Path) -> np.ndarray:
    return np.array([float(r["dx_norm"]) for r in csv.DictReader(open(csv_path))])


def rec_index_of_activation_rows(act_clean_dir: Path, rows: list[dict]) -> np.ndarray:
    """Map activation-order rows → attack_records.csv rows.

    ``collect_activations`` renumbers its output as ``batch_{enumeration index}`` while
    enumerating ``sorted(glob(...))`` of the input. Reading those files back with
    ``sorted(glob(...))`` therefore yields a DIFFERENT permutation of the source blocks
    as soon as there are ≥11 files ("batch_10" sorts before "batch_2"). With 3 files the
    permutation is the identity, which is why a 3-batch smoke cannot expose this.

    We do not assume that mapping: each activation file is matched to the records block
    whose label vector it reproduces EXACTLY (32 labels over 10 classes ⇒ a collision is
    ~1e-32), and the result is asserted to be a bijection. Returns ``rec_of_act`` so that
    ``out[rec_of_act] = arr_in_activation_order`` puts an array into records order.
    """
    blocks: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        blocks.setdefault(r["file"], []).append(i)
    labels_of_block = {f: [int(rows[i]["label"]) for i in idx] for f, idx in blocks.items()}

    rec_of_act: list[int] = []
    used: set[str] = set()
    for f in sorted(act_clean_dir.glob("*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        lab = [int(v) for v in d["labels"].tolist()]
        match = [b for b, bl in labels_of_block.items() if b not in used and bl == lab]
        if len(match) != 1:
            raise RuntimeError(
                f"activation file {f.name} matched {len(match)} records blocks by label "
                f"vector (expected exactly 1) — cannot establish row pairing"
            )
        used.add(match[0])
        rec_of_act.extend(blocks[match[0]])
    if len(rec_of_act) != len(rows) or len(set(rec_of_act)) != len(rows):
        raise RuntimeError("activation→records mapping is not a bijection")
    return np.asarray(rec_of_act)


def to_records_order(arr: np.ndarray, rec_of_act: np.ndarray) -> np.ndarray:
    out = np.empty_like(arr)
    out[rec_of_act] = arr
    return out


def pick_layer_key(d: dict, layer: str) -> str:
    want = f"encoder_layer_{layer.split('_')[-1]}."
    keys = [k for k in d if k != "labels"]
    m = [k for k in keys if want in k]
    if m:
        return m[0]
    if len(keys) == 1:
        return keys[0]
    raise KeyError(f"no activation key for {layer} in {list(d)}")


def pooled_activations(act_dir: Path, layer: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean-pooled activations (N, D) + labels, in sorted(glob) order (the pairing order)."""
    files = sorted(f for f in act_dir.glob("*.pt") if f.name != "latents_all.pt")
    xs, ls = [], []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        a = d[pick_layer_key(d, layer)].float()
        xs.append(a.mean(dim=1) if a.dim() == 3 else a)
        if "labels" in d:
            ls.append(d["labels"])
    return torch.cat(xs, 0).numpy(), (torch.cat(ls, 0).numpy() if ls else np.array([]))


def latents(lat_dir: Path) -> np.ndarray:
    d = torch.load(lat_dir / "latents_all.pt", map_location="cpu", weights_only=False)
    return d["latents"].float().numpy()


def auc_pair(clean: np.ndarray, pert: np.ndarray, mask: np.ndarray | None) -> dict:
    if mask is not None:
        clean, pert = clean[mask], pert[mask]
    n = clean.shape[0]
    X = np.concatenate([clean, pert], 0)
    y = np.concatenate([np.zeros(n), np.ones(n)])
    g = np.concatenate([np.arange(n), np.arange(n)])
    r = grouped_cv_auc(X, y, g)
    return {"roc_auc_mean": round(r["roc_auc_mean"], 4),
            "roc_auc_std": round(r["roc_auc_std"], 4),
            "pr_auc_mean": round(r["pr_auc_mean"], 4),
            "n": r["n"], "n_folds": r["n_splits"]}


def describe(v: np.ndarray) -> dict:
    if v.size == 0:
        return {"n": 0}
    q1, med, q3 = (float(x) for x in np.percentile(v, [25, 50, 75]))
    return {
        "n": int(v.size), "mean": float(np.mean(v)), "std": float(np.std(v)),
        "median": med, "q1": q1, "q3": q3, "iqr": q3 - q1,
        "min": float(np.min(v)), "max": float(np.max(v)),
        "frac_le_0.30": float(np.mean(v <= 0.30)),
        "frac_le_0.09": float(np.mean(v <= 0.09)),
    }


def sae_health(path: Path) -> dict:
    h = json.loads(Path(path).read_text())
    return {
        "source": str(path),
        "reconstruction_fve": h["reconstruction_fve"],
        "L0_mean": h["L0_mean"],
        "dead_feature_fraction": h["dead_feature_fraction"],
        "train_mode": h.get("train_mode"),
        "training_parents": h.get("training_parents"),
        "fve_gate_pass": bool(h["reconstruction_fve"] >= 0.9),
        "dead_gate_pass": bool(h["dead_feature_fraction"] <= 0.30),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="experiment run output dir")
    ap.add_argument("--records", required=True)
    ap.add_argument("--dx-mlp10", required=True)
    ap.add_argument("--dx-mlp11", required=True)
    ap.add_argument("--activations", required=True, help=".../act/activations")
    ap.add_argument("--lat-mlp10", required=True, help=".../lat_mlp10/latents")
    ap.add_argument("--lat-mlp11", required=True)
    ap.add_argument("--sae-mlp10-health", required=True)
    ap.add_argument("--sae-mlp11-health", required=True)
    ap.add_argument("--asr", required=True)
    ap.add_argument("--attack-meta", required=True)
    ap.add_argument("--clean-preds", required=True,
                    help="clean_predictions.csv — per-image clean correctness")
    ap.add_argument("--variant", default="cw_mindisp")
    args = ap.parse_args()

    out = Path(args.out)
    rows = list(csv.DictReader(open(args.records)))
    n = len(rows)
    success = np.array([int(r["success"]) == 1 for r in rows])
    meta = json.loads(Path(args.attack_meta).read_text())
    asr_json = json.loads(Path(args.asr).read_text())

    # Everything produced by collect_activations (dx CSVs, activations, latents) is in
    # activation-file order, which is a permutation of records order — resolve it once.
    act = Path(args.activations)
    rec_of_act = rec_index_of_activation_rows(act / "clean", rows)
    dx10 = to_records_order(read_dx(Path(args.dx_mlp10)), rec_of_act)
    dx11 = to_records_order(read_dx(Path(args.dx_mlp11)), rec_of_act)
    if not (len(dx10) == len(dx11) == n):
        raise RuntimeError(f"row mismatch: records={n} dx10={len(dx10)} dx11={len(dx11)}")

    # An image the model already gets wrong is "attacked" at zero displacement (the
    # search succeeds at step 0, on the clean image). Those are not attacks: the FLOOR
    # SET conditions on clean-correct, matching the standard ASR convention.
    cp = list(csv.DictReader(open(args.clean_preds)))
    if len(cp) != n:
        raise RuntimeError(f"clean_predictions rows ({len(cp)}) != records ({n})")
    if [int(r["label"]) for r in cp] != [int(r["label"]) for r in rows]:
        raise RuntimeError("clean_predictions is not in attack_records row order")
    clean_correct = np.array([int(r["clean_correct"]) == 1 for r in cp])
    floor_set = success & clean_correct

    # ---------------- min_displacement_floor.csv ----------------
    floor_csv = out / "min_displacement_floor.csv"
    with floor_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row_idx", "label", "clean_correct", "success", "in_floor_set",
                    "c_best", "margin_final",
                    "dx_floor_mlp10", "dx_mlp11", "dx_floor_internal_mlp10",
                    "input_l2_pixel", "input_l2_normalized", "input_linf_pixel",
                    "n_success_steps"])
        for i, r in enumerate(rows):
            w.writerow([i, r["label"], int(clean_correct[i]), r["success"],
                        int(floor_set[i]), r["c_best"], r["margin_best"],
                        f"{dx10[i]:.6g}", f"{dx11[i]:.6g}", r["dx_floor_internal"],
                        r["input_l2_pixel"], r["input_l2_normalized"],
                        r["input_linf_pixel"], r["n_success_steps"]])
    print(f"wrote {floor_csv} ({n} rows, floor set {int(floor_set.sum())})", flush=True)

    # ---------------- floor_summary.json ----------------
    l2p = np.array([float(r["input_l2_pixel"]) for r in rows])
    l2n = np.array([float(r["input_l2_normalized"]) for r in rows])
    summary = {
        "experiment": "2026-07-25_min-displacement-cw",
        "label": "EXPLORATORY",
        "n_images": n,
        "n_clean_correct": int(clean_correct.sum()),
        "n_success_any": int(success.sum()),
        "n_floor": int(floor_set.sum()),
        "asr_attack_internal_all": float(success.mean()),
        "asr_on_clean_correct": float(success[clean_correct].mean()),
        "asr_compute_asr": asr_json["attack_success_rate"],
        "clean_accuracy": asr_json["clean_accuracy"],
        "attack_accuracy": asr_json["attack_accuracy"],
        "floor_definition": (
            "per image, the smallest realized ‖Δx‖ (mean-pooled, mlp_10) among steps "
            "of the c binary search whose top-1 was misclassified — an UPPER BOUND on "
            "the true minimum displacement (a smaller one may exist and was not found)"
        ),
        "floor_set_definition": (
            "success AND the model classified the CLEAN image correctly. The clean-correct "
            "condition is a post-hoc restriction (not a moved threshold): an already-"
            "misclassified image is 'attacked' at exactly zero displacement, which is an "
            "artifact, not a minimal attack. It removes n=%d zeros and therefore moves "
            "the headline UP — the conservative direction." % int((~clean_correct).sum())
        ),
        "floor_dx_mlp10": describe(dx10[floor_set]),
        "floor_dx_mlp11": describe(dx11[floor_set]),
        "floor_dx_mlp10_unconditioned": describe(dx10[success]),
        "dx_mlp10_all_images": describe(dx10),
        "input_l2_pixel_floor_set": describe(l2p[floor_set]),
        "input_l2_normalized_floor_set": describe(l2n[floor_set]),
        "input_linf_pixel_floor_set": describe(
            np.array([float(r["input_linf_pixel"]) for r in rows])[floor_set]),
        "attack_params": meta["attack"],
        "timing": meta["timing"],
        "anchors": ANCHORS,
        "matched_displacement_contrast": {
            "why": "the informative comparison is not the floor's AUC alone but the AUC "
                   "of a BENIGN family at the same ‖Δx‖ — that is what separates "
                   "'the detector reads displacement' from 'it reads structure'",
            "benign_jpeg_matched_l2": {
                "dx_mlp10": 0.2836050421046093,
                "auc_z_mlp10": 0.6038115234375001,
                "auc_z_source": "experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval/"
                                "metrics.json (per_family.benign_jpeg_compression.roc_auc_mean)",
                "dx_source": "experiments/2026-07-23_jpeg-matched-l2-dx/outputs/"
                             "displacement_summary.json",
            },
            "caveat": "the two differ sharply in INPUT norm (see input_l2/linf above vs "
                      "jpeg's normalized-space L2 6.907), so an input-driven "
                      "out-of-distribution explanation is not excluded by this run",
        },
    }
    (out / "floor_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in
                      ("n_images", "n_clean_correct", "n_floor",
                       "asr_on_clean_correct", "floor_dx_mlp10")}, indent=2), flush=True)

    # ---------------- detection_auc.json ----------------
    det = {
        "protocol": "grouped_cv_auc (GroupKFold k=5 by source image, standardize on "
                    "train fold only, logistic LBFGS max_iter=1000) — clean vs floor set",
        "sae_health": {
            "mlp_10": sae_health(Path(args.sae_mlp10_health)),
            "mlp_11": sae_health(Path(args.sae_mlp11_health)),
        },
        "cells": {},
    }
    labels_by_dir = {}
    for layer in ("mlp_10", "mlp_11"):
        xc, lc = pooled_activations(act / "clean", layer)
        xa, la = pooled_activations(act / args.variant, layer)
        labels_by_dir[layer] = (to_records_order(lc, rec_of_act),
                                to_records_order(la, rec_of_act))
        xc = to_records_order(xc, rec_of_act)
        xa = to_records_order(xa, rec_of_act)
        det["cells"][f"x@{layer}"] = {
            "floor_set": auc_pair(xc, xa, floor_set),
            "all_images": auc_pair(xc, xa, None),
        }
        del xc, xa
    for layer, lat_dir in (("mlp_10", args.lat_mlp10), ("mlp_11", args.lat_mlp11)):
        zc = to_records_order(latents(Path(lat_dir) / "clean"), rec_of_act)
        za = to_records_order(latents(Path(lat_dir) / args.variant), rec_of_act)
        det["cells"][f"z@{layer}"] = {
            "floor_set": auc_pair(zc, za, floor_set),
            "all_images": auc_pair(zc, za, None),
        }
        del zc, za
    (out / "detection_auc.json").write_text(json.dumps(det, indent=2))
    print(json.dumps({k: v["floor_set"]["roc_auc_mean"] for k, v in det["cells"].items()},
                     indent=2), flush=True)

    # ---------------- sanity.json (CLAUDE.md §5) ----------------
    lc10, la10 = labels_by_dir["mlp_10"]
    labels_align = bool(lc10.size and la10.size and np.array_equal(lc10, la10))
    rec_labels = np.array([int(r["label"]) for r in rows])
    internal = np.array([float(r["dx_returned_internal"]) for r in rows])
    dx_agree = float(np.max(np.abs(internal - dx10)))
    sanity = {
        "clean_alignment_ok": bool(labels_align and np.array_equal(rec_labels, lc10)),
        "labels_n": int(lc10.size),
        "activation_row_order": {
            "note": "collect_activations renumbers batch files by enumeration over "
                    "sorted(glob), so reading them back sorted permutes the source "
                    "blocks once there are >=11 files. Every activation-derived array "
                    "(dx, x, z) is mapped back to attack_records order by matching "
                    "label vectors block-by-block (verified bijection), NOT by assuming "
                    "the renumbering. A 3-batch smoke cannot expose this (identity).",
            "is_identity": bool(np.array_equal(rec_of_act, np.arange(n))),
        },
        "clean_correct_conditioning": {
            "n_clean_wrong": int((~clean_correct).sum()),
            "n_zero_displacement_rows": int((dx10 < 1e-4).sum()),
            "note": "images the model already misclassifies 'succeed' at zero "
                    "displacement; they are excluded from the floor set. The two counts "
                    "should coincide — if they do not, something other than clean "
                    "misclassification is producing zero-displacement successes.",
            "counts_agree": bool(int((~clean_correct).sum()) == int((dx10 < 1e-4).sum())),
        },
        "pixel_box_check": meta["pixel_box_check"],
        "normalization_space": "attack optimized in pixel [0,1] via tanh reparam; "
                               "no clamp in normalized space (bug nº1 guard)",
        "layer_provenance": {
            "attack_objective_layer": meta["target_layer"],
            "displacement_layers_measured": ["mlp_10", "mlp_11"],
            "sae_mlp10": det["sae_health"]["mlp_10"]["source"],
            "sae_mlp11": det["sae_health"]["mlp_11"]["source"],
        },
        "internal_vs_canonical_dx_mlp10": {
            "max_abs_diff": dx_agree,
            "ok": bool(dx_agree < 1e-2),
            "note": "attacker's own ‖Δh‖ vs cli/compute_displacement on collected "
                    "activations — must agree to float noise",
        },
        "asr_internal_vs_compute_asr": {
            "internal": float(success.mean()),
            "compute_asr": asr_json["attack_success_rate"],
            "clean_accuracy": asr_json["clean_accuracy"],
            "note": "compute_asr is (clean_acc - attack_acc)/clean_acc over ALL images; "
                    "internal is the per-image flip rate of the returned candidates — "
                    "they differ where the model was already wrong on the clean image",
        },
        "sae_gates": {
            "mlp_10": {k: det["sae_health"]["mlp_10"][k]
                       for k in ("reconstruction_fve", "dead_feature_fraction",
                                 "fve_gate_pass", "dead_gate_pass")},
            "mlp_11": {k: det["sae_health"]["mlp_11"][k]
                       for k in ("reconstruction_fve", "dead_feature_fraction",
                                 "fve_gate_pass", "dead_gate_pass")},
            "note": "reported as measured; gates are NOT relaxed. A failed gate makes "
                    "that layer's z reading untrustworthy, not the x reading.",
        },
    }
    (out / "sanity.json").write_text(json.dumps(sanity, indent=2))
    print(json.dumps(sanity, indent=2), flush=True)

    # ---------------- verdict helper (branch 1/2/3, mechanical) ----------------
    med = summary["floor_dx_mlp10"].get("median")
    frac = summary["floor_dx_mlp10"].get("frac_le_0.30")
    auc_z10 = det["cells"]["z@mlp_10"]["floor_set"]["roc_auc_mean"]
    auc_x10 = det["cells"]["x@mlp_10"]["floor_set"]["roc_auc_mean"]
    if med is not None:
        if med <= 0.30:
            branch = "1 — floor lands in the benign band (≤0.30)"
        elif med >= 1.5:
            branch = "2 — no success found below ~1.5 under this attack (hedged)"
        else:
            branch = "3 — gradual trade-off between the benign band and the FGSM scale"
    else:
        branch = "undetermined (no successful images)"
    verdict = {
        "branch": branch,
        "n_floor_set": int(floor_set.sum()),
        "floor_median_dx_mlp10": med,
        "frac_floor_le_0.30": frac,
        "auc_x_mlp10_floor_set": auc_x10,
        "auc_z_mlp10_floor_set": auc_z10,
        "benign_jpeg_auc_z_at_dx_0.284": 0.6038115234375001,
        "caveat": "the floor is an upper bound on the minimum: it says a successful "
                  "attack exists at that displacement, never that none exists below it",
        "flag_for_breno": (
            "at comparable ‖Δx‖ (~0.29 vs jpeg's 0.284) the detector's z-AUC differs by "
            "a wide margin (see the two fields above). That is a matched-displacement "
            "asymmetry and it touches the paper's claim, so it is REPORTED here and NOT "
            "interpreted: the input-norm gap between the two families (Linf ~0.13 vs "
            "jpeg compression) leaves an input-driven OOD explanation open, and settling "
            "it needs a control this run does not contain."
        ),
    }
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()

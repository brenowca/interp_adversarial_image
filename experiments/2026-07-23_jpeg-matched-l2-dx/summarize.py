#!/usr/bin/env python3
"""Sanity checks + displacement_summary.json for the jpeg-matched-l2-dx run.

Runs AFTER the compute_displacement CLIs, on a compute node (streams batch files —
never concatenates a full family; the login node is off-limits anyway, CLAUDE.md §6).

Checks (job fails on any False):
  1. l2_match_ok      — input L2 recomputed from frozen attack images (normalized space,
                        same code path as scripts/cross_validation.sh l2_report)
                        reproduces the 2026-06-29 metrics.json l2_report within 1%.
  2. labels_align_ok  — labels identical batch-for-batch across every activation source.
  3. clean_alignment_ok — clean mlp_10 activations allclose (atol 1e-4) between
                        acts_mlp10/clean and the co-located cleans of the source runs.

Usage: summarize.py EXPDIR ACTS10 JPEG29 BASE23
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

EXPDIR, ACTS10, JPEG29, BASE23 = (Path(a) for a in sys.argv[1:5])
OUT = EXPDIR / "outputs"

L2_REF_PATH = (
    JPEG29.parents[1] / "metrics.json"
)  # .../h2_crossval/metrics.json (l2_report source)
SMOKE_REF_PATH = (
    EXPDIR.parent / "2026-07-21_attack-lib-smoke" / "outputs" / "smoke_results.json"
)
L2_TOL_REL = 0.01
CLEAN_ATOL = 1e-4


def batches(d: Path) -> list[Path]:
    fs = sorted(Path(p) for p in glob.glob(str(d / "batch_*.pt")))
    if not fs:
        raise RuntimeError(f"no batch_*.pt in {d}")
    return fs


def load(p: Path) -> dict:
    return torch.load(p, map_location="cpu", weights_only=False)


def input_l2(pert_dir: Path, clean_dir: Path) -> dict:
    """Per-image L2 in normalized space — mirrors cross_validation.sh l2_report."""
    l2 = []
    for pf, cf in zip(batches(pert_dir), batches(clean_dir)):
        a = load(pf)["images"].float()
        b = load(cf)["images"].float()
        l2 += (a - b).flatten(1).norm(dim=1).tolist()
    return {"l2_mean": float(np.mean(l2)), "n": len(l2)}


def act_key(d: dict, layer: str) -> str:
    num = layer.split("_")[-1]
    want = f"encoder_layer_{num}."
    ks = [k for k in d if k != "labels" and want in k]
    if not ks:
        raise KeyError(f"no key for {layer} in {list(d)}")
    return ks[0]


def csv_stats(name: str) -> dict:
    path = OUT / name
    dx, xc = [], []
    layer = family = None
    with path.open() as f:
        for row in csv.DictReader(f):
            dx.append(float(row["dx_norm"]))
            xc.append(float(row["x_clean_norm"]))
            layer, family = row["layer"], row["family"]
    dx = np.array(dx)
    return {
        "source_csv": str(path),
        "family": family,
        "layer": layer,
        "n": len(dx),
        "dx_norm_mean": float(dx.mean()),
        "dx_norm_std": float(dx.std(ddof=1)),
        "dx_norm_min": float(dx.min()),
        "dx_norm_max": float(dx.max()),
        "x_clean_norm_mean": float(np.mean(xc)),
    }


# ---------- 1. input-L2 vs the recorded l2_report ----------
ref = json.load(open(L2_REF_PATH))["l2_report"]
meas = {
    "benign_jpeg_compression": input_l2(
        JPEG29 / "attacks/attacks/benign_jpeg_compression",
        JPEG29 / "attacks/attacks/clean",
    ),
    "stego": input_l2(BASE23 / "attacks/attacks/stego", BASE23 / "attacks/attacks/clean"),
    "fgsm": input_l2(BASE23 / "attacks/attacks/fgsm", BASE23 / "attacks/attacks/clean"),
}
l2_checks = {}
for fam, m in meas.items():
    r = ref[fam]["l2_mean"]
    m["l2_ref"] = r
    m["l2_ref_source"] = str(L2_REF_PATH)
    m["rel_err_vs_ref"] = abs(m["l2_mean"] - r) / r
    l2_checks[fam] = m["rel_err_vs_ref"] <= L2_TOL_REL
meas["benign_jpeg_compression"]["ratio_to_fgsm"] = (
    meas["benign_jpeg_compression"]["l2_mean"] / meas["fgsm"]["l2_mean"]
)
meas["stego"]["ratio_to_fgsm"] = meas["stego"]["l2_mean"] / meas["fgsm"]["l2_mean"]
l2_match_ok = all(l2_checks.values())
print(f"l2_match_ok={l2_match_ok}  {json.dumps(l2_checks)}")

# ---------- 2 + 3. clean alignment across activation sources ----------
srcs = {
    "acts_mlp10_clean": ACTS10 / "clean",
    "jpeg29_clean": JPEG29 / "activations/activations/clean",
    "base23_clean": BASE23 / "activations/activations/clean",
}
labels_align_ok = True
clean_alignment_ok = True
ref_files = batches(srcs["acts_mlp10_clean"])
for name in ("jpeg29_clean", "base23_clean"):
    for rf, of in zip(ref_files, batches(srcs[name])):
        a, b = load(rf), load(of)
        if not torch.equal(a["labels"], b["labels"]):
            labels_align_ok = False
        ka, kb = act_key(a, "mlp_10"), act_key(b, "mlp_10")
        if not torch.allclose(a[ka].float(), b[kb].float(), atol=CLEAN_ATOL):
            clean_alignment_ok = False
    print(f"aligned vs {name}: labels={labels_align_ok} acts={clean_alignment_ok}")

# also: pert dirs used must carry the same labels as their own clean (row pairing)
for pert, clean in [
    (ACTS10 / "benign_jpeg_compression", ACTS10 / "clean"),
    (ACTS10 / "stego", ACTS10 / "clean"),
    (JPEG29 / "activations/activations/benign_jpeg_compression",
     JPEG29 / "activations/activations/clean"),
    (BASE23 / "activations/activations/stego",
     BASE23 / "activations/activations/clean"),
]:
    for pf, cf in zip(batches(pert), batches(clean)):
        if not torch.equal(load(pf)["labels"], load(cf)["labels"]):
            labels_align_ok = False
            print(f"LABEL MISMATCH: {pf} vs {cf}")

# ---------- summary ----------
smoke = json.load(open(SMOKE_REF_PATH))["displacement_mean_dx"]
summary = {
    "experiment": "2026-07-23_jpeg-matched-l2-dx",
    "eps": 0.004,
    "target_layer_canonical": "encoder.layers.encoder_layer_10.mlp",
    "displacement": {
        "jpeg_mlp_10": csv_stats("displacement_jpeg_mlp_10.csv"),
        "stego_mlp_10": csv_stats("displacement_stego_mlp_10.csv"),
        "jpeg_mlp_11": csv_stats("displacement_jpeg_mlp_11.csv"),
        "stego_mlp_11": csv_stats("displacement_stego_mlp_11.csv"),
    },
    "input_l2": meas,
    "smoke_reference_dx_mlp_10": {
        "source": str(SMOKE_REF_PATH),
        **{k: float(v) for k, v in smoke.items()},
    },
    "notes": {
        "stego": "perturbation control (input L2 ~2.24, NOT matched-L2; ASR≈0) — not an attack",
        "layers_absent": "mlp_0/3/6/9 activations do not exist for these families (hooks were mlp_10/11 only); not regenerated",
    },
    "sanity": {
        "l2_match_ok": bool(l2_match_ok),
        "l2_per_family": l2_checks,
        "labels_align_ok": bool(labels_align_ok),
        "clean_alignment_ok": bool(clean_alignment_ok),
        "l2_tolerance_rel": L2_TOL_REL,
        "clean_allclose_atol": CLEAN_ATOL,
    },
}
out_path = OUT / "displacement_summary.json"
json.dump(summary, open(out_path, "w"), indent=2)
print(json.dumps(summary["displacement"], indent=2))
print(json.dumps(summary["sanity"], indent=2))
print(f"wrote {out_path}")

if not (l2_match_ok and labels_align_ok and clean_alignment_ok):
    sys.exit("SANITY CHECK FAILED — see displacement_summary.json")

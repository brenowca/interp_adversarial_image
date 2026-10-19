#!/usr/bin/env python3
"""P7 pilot — input-space sanity for APGD-CE (outcome-blind; no detector).

Pairs ``<attacks-dir>/clean/batch_{i}.pt`` with ``<attacks-dir>/<attack>/batch_{i}.pt``
BY INDEX (not sorted glob — JOURNAL_V3 §1 rule 6) and asserts equal label vectors per
pair. Per image it records:

  * ``l2_norm``  — ‖adv − clean‖₂ in the saved (ImageNet-normalized) space: the same
                   arithmetic as the H2-v2 ``l2_report`` (FGSM@0.004 = 6.85) and
                   ``pgd_l2.json``, so the matched-L2 ratio is like-for-like.
  * ``linf_pix`` — max |adv − clean| in [0,1] pixel space (must be ≤ ε; §5.1).
  * ``flipped``  — clean correct AND adversarial wrong (``per_example_flips``, P2/§5.4).

Writes ``per_example_inputs.csv`` and ``inputs_summary.json``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from adv_interp.analysis.success_conditioning import per_example_flips
from adv_interp.config import load_config
from adv_interp.models.vision_models import load_model

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-config", required=True)
    ap.add_argument("--attacks-dir", required=True, help="Dir with clean/ and <attack>/")
    ap.add_argument("--attack-name", default="apgd")
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config, model=args.model_config)
    model = load_model(cfg.model).eval()
    device = next(model.parameters()).device

    root = Path(args.attacks_dir)
    n_files = len(list((root / "clean").glob("batch_*.pt")))
    assert n_files == len(list((root / args.attack_name).glob("batch_*.pt"))), "file count mismatch"

    rows, labels_ok = [], True
    for i in range(n_files):
        c = torch.load(root / "clean" / f"batch_{i}.pt", map_location="cpu", weights_only=False)
        a = torch.load(root / args.attack_name / f"batch_{i}.pt", map_location="cpu", weights_only=False)
        labels_ok &= bool(torch.equal(c["labels"], a["labels"]))
        xc, xa, y = c["images"].float(), a["images"].float(), c["labels"]
        l2 = (xa - xc).flatten(1).norm(dim=1)
        linf = ((xa * STD + MEAN) - (xc * STD + MEAN)).flatten(1).abs().amax(1)
        flips = per_example_flips(model, xc, xa, y, device=device)
        with torch.no_grad():
            clean_ok = (model(xc.to(device)).argmax(1).cpu() == y).numpy()
            adv_ok = (model(xa.to(device)).argmax(1).cpu() == y).numpy()
        for r in range(len(y)):
            rows.append([i, r, int(y[r]), bool(clean_ok[r]), bool(adv_ok[r]), bool(flips[r]),
                         float(l2[r]), float(linf[r])])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["batch", "row", "label", "clean_correct", "adv_correct", "flipped", "l2_norm", "linf_pix"]
    with (out / "per_example_inputs.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(rows)

    arr = {k: np.array([r[j] for r in rows]) for j, k in enumerate(cols)}
    clean_acc, adv_acc = arr["clean_correct"].mean(), arr["adv_correct"].mean()
    summary = {
        "attack": args.attack_name,
        "eps": args.eps,
        "n": len(rows),
        "labels_align_ok": labels_ok,
        "clean_acc": float(clean_acc),
        "adv_acc": float(adv_acc),
        "asr_aggregate": float((clean_acc - adv_acc) / clean_acc),  # compute_asr formula
        "flip_rate_on_clean_correct": float(arr["flipped"].sum() / arr["clean_correct"].sum()),
        "n_flipped": int(arr["flipped"].sum()),
        "l2_norm_mean": float(arr["l2_norm"].mean()),
        "l2_norm_std": float(arr["l2_norm"].std()),
        "linf_pix_max": float(arr["linf_pix"].max()),
        "linf_ok": bool(arr["linf_pix"].max() <= args.eps + 1e-5),
        "n_unperturbed": int((arr["l2_norm"] == 0).sum()),
    }
    (out / "inputs_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

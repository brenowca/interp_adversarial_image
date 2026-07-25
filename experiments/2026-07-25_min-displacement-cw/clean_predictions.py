#!/usr/bin/env python3
"""Per-image clean prediction / correctness, in attack_records.csv row order.

Needed because an image the model ALREADY misclassifies is "successfully attacked" at
zero displacement — the search succeeds at step 0, where x(w₀) is the clean image. Those
rows are not attacks; they are a floor of exactly 0 that would silently drag the floor
distribution down. `compute_asr` only reports the aggregate accuracy, so we emit the
per-image flag here and condition the floor set on it downstream.

Reads the clean batches in ``sorted(glob)`` order — the same order ``run_attack.py``
used — so row i here is row i of attack_records.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from adv_interp.config import load_config
from adv_interp.models.vision_models import load_model


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-config", dest="model_config", required=True)
    ap.add_argument("--clean-dir", required=True, help="<out>/gen/attacks/clean")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config, model=args.model_config)
    model = load_model(cfg.model)
    model.eval()
    device = next(model.parameters()).device

    files = sorted(Path(args.clean_dir).glob("batch_*.pt"))
    if not files:
        raise RuntimeError(f"no batch_*.pt under {args.clean_dir}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = n_correct = 0
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row_idx", "file", "idx_in_file", "label", "pred", "clean_correct"])
        for f in files:
            d = torch.load(f, map_location="cpu", weights_only=False)
            labels = d["labels"]
            preds = model(d["images"].to(device)).argmax(dim=1).cpu()
            for j in range(len(labels)):
                ok = int(preds[j]) == int(labels[j])
                w.writerow([n, f.name, j, int(labels[j]), int(preds[j]), int(ok)])
                n += 1
                n_correct += ok
    print(f"wrote {out}: n={n} clean_correct={n_correct} ({n_correct / n:.4f})", flush=True)


if __name__ == "__main__":
    main()

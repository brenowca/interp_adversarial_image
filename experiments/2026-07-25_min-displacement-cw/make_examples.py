#!/usr/bin/env python3
"""Render qualitative examples of the minimal-displacement attack.

Side-by-side with E7's CW-L2 (minimal *input* norm) on the SAME source images, which
is the point the numbers make abstractly: the two attacks optimize different axes, so
one is nearly invisible and lands far in activation space, the other is plainly visible
and barely moves the activation.

Every number printed on the figure is recomputed here from the images themselves —
predictions and ‖Δx‖ come from a forward pass, never from a CSV join (the row order of
activation-derived CSVs is permuted, see analyze.py:rec_index_of_activation_rows).

Emits <out>/figures/attack_examples.png + examples_metrics.csv (the numbers behind it).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from adv_interp.config import load_config
from adv_interp.models.vision_models import load_model

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1)


def to01(x: torch.Tensor) -> torch.Tensor:
    return (x * STD + MEAN).clamp(0, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-config", dest="model_config", required=True)
    ap.add_argument("--clean-dir", required=True)
    ap.add_argument("--mindisp-dir", required=True)
    ap.add_argument("--cw-dir", required=True, help="E7 CW-L2 attack dir (same sources)")
    ap.add_argument("--target-layer", default="encoder.layers.encoder_layer_10.mlp")
    ap.add_argument("--picks", required=True,
                    help="comma-separated file:idx:tag, e.g. batch_37.pt:4:min")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config, model=args.model_config)
    model = load_model(cfg.model)
    model.eval()
    device = next(model.parameters()).device

    # differentiable-free activation tap at the probed layer
    module = model.model
    for attr in args.target_layer.split("."):
        module = getattr(module, attr)
    cap = {}
    module.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o.detach()))

    @torch.no_grad()
    def probe(x):
        logits = model(x.to(device))
        h = cap["h"]
        h = h.mean(dim=1) if h.dim() == 3 else h
        return logits.cpu(), h.cpu()

    picks = [p.split(":") for p in args.picks.split(",")]
    rows, panels = [], []
    for fname, idx, tag in picks:
        idx = int(idx)
        clean = torch.load(Path(args.clean_dir) / fname, weights_only=False)
        mind = torch.load(Path(args.mindisp_dir) / fname, weights_only=False)
        cw = torch.load(Path(args.cw_dir) / fname, weights_only=False)
        label = int(clean["labels"][idx])
        assert int(mind["labels"][idx]) == label == int(cw["labels"][idx]), "pairing broken"

        batch = torch.stack([clean["images"][idx], cw["images"][idx], mind["images"][idx]])
        logits, h = probe(batch)
        preds = logits.argmax(1).tolist()
        dx_cw = float((h[1] - h[0]).norm())
        dx_md = float((h[2] - h[0]).norm())

        c01, w01, m01 = to01(batch[0:1])[0], to01(batch[1:2])[0], to01(batch[2:3])[0]
        d_cw, d_md = (w01 - c01).abs(), (m01 - c01).abs()
        rows.append({
            "tag": tag, "file": fname, "idx": idx, "true": CLASSES[label],
            "pred_clean": CLASSES[preds[0]], "pred_cw": CLASSES[preds[1]],
            "pred_mindisp": CLASSES[preds[2]],
            "dx_mlp10_cw": round(dx_cw, 4), "dx_mlp10_mindisp": round(dx_md, 4),
            "linf_px_cw": round(float(d_cw.max()), 4),
            "linf_px_mindisp": round(float(d_md.max()), 4),
            "l2_px_cw": round(float((w01 - c01).flatten().norm()), 4),
            "l2_px_mindisp": round(float((m01 - c01).flatten().norm()), 4),
        })
        panels.append((tag, label, preds, c01, w01, m01, d_cw, d_md, dx_cw, dx_md))

    with (out / "figures" / "examples_metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    n = len(panels)
    fig, axes = plt.subplots(n, 5, figsize=(15.5, 3.15 * n))
    if n == 1:
        axes = axes[None, :]
    titles = ["clean", "CW-L2 (input mínimo)  [E7]", "|Δ| ×5",
              "min-deslocamento  [este exp.]", "|Δ| ×5"]
    for r, (tag, label, preds, c01, w01, m01, d_cw, d_md, dx_cw, dx_md) in enumerate(panels):
        imgs = [c01, w01, (d_cw * 5).clamp(0, 1), m01, (d_md * 5).clamp(0, 1)]
        subs = [f"pred: {CLASSES[preds[0]]}",
                f"pred: {CLASSES[preds[1]]}   ‖Δx‖={dx_cw:.3f}",
                f"L∞={float(d_cw.max()):.3f}",
                f"pred: {CLASSES[preds[2]]}   ‖Δx‖={dx_md:.3f}",
                f"L∞={float(d_md.max()):.3f}"]
        for c in range(5):
            ax = axes[r, c]
            ax.imshow(imgs[c].permute(1, 2, 0).numpy())
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=11)
            ax.set_xlabel(subs[c], fontsize=9)
        axes[r, 0].set_ylabel(f"{tag}\n({CLASSES[label]})", fontsize=10)
    fig.suptitle(
        "Ataques em ViT-B/16 + CIFAR-10: norma de input mínima vs deslocamento de ativação mínimo\n"
        "‖Δx‖ = deslocamento da ativação mean-pooled em mlp_10 (âncoras: jpeg matched-L2 0.284 · FGSM ε=0.004 2.001)",
        fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    png = out / "figures" / "attack_examples.png"
    fig.savefig(png, dpi=140)
    print(f"wrote {png}")
    for r in rows:
        print(r, flush=True)


if __name__ == "__main__":
    main()

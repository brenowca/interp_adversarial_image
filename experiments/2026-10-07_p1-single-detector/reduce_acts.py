#!/usr/bin/env python3
"""P1 — reduce 6-layer token activations to the per-image P1 inputs (outcome-blind).

One streaming pass over ``<acts-dir>/<family>/batch_*.pt`` (layout written by
``adv_interp.cli.collect_activations`` with ``config/model/vit_b16_6layer.yaml``).
For every family and layer it emits:

  * ``x``  — mean-pooled raw activations, (N, 768) float32  (rep ``x``)
  * ``z``  — mean-pooled SAE latents, (N, 1024) float32     (rep ``z``; only if an
             SAE is given for that layer — same arithmetic as ``encode_latents``:
             per-token ``relu(enc(a))`` then mean over tokens)
  * ``labels`` per family (the join key — JOURNAL_V3 §1 rule 6)
  * ``displacement.csv`` — per-example ‖Δx‖ = ‖mean_tok(pert) − mean_tok(clean)‖₂,
    same arithmetic and schema as ``adv_interp.cli.compute_displacement`` (+ a
    ``label`` column), all layers × perturbed families.

File order is ``sorted(glob)`` exactly like ``compute_displacement`` /
``encode_latents``, so ``source_idx`` here == row index there. That order is a
permutation of image order once ≥ 11 files exist (CLUSTER_NOTES 2026-07-25); every
consumer must therefore join on label vectors, which this script records.

No detector, no scores: nothing here crosses a detector score with a family.

Usage:
  python reduce_acts.py --acts-dir <.../acts/activations> \
      --sae-template '<.../sae_{layer}/sae/sae.pt>' --out <dir> [--device cuda]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from adv_interp.cli.compute_displacement import pick_layer_key
from adv_interp.sae.autoencoder import SparseAutoencoder

LAYERS = ["mlp_0", "mlp_3", "mlp_6", "mlp_9", "mlp_10", "mlp_11"]
FAMILIES = ["clean", "fgsm", "benign_gaussian_noise", "benign_gaussian_blur",
            "benign_jpeg_compression", "benign_random_dropout"]


def hb(msg: str) -> None:
    print(f"===[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_sae(path: Path, device) -> SparseAutoencoder:
    sd = torch.load(path, map_location="cpu", weights_only=False)
    w = sd["encoder.weight"]
    sae = SparseAutoencoder(input_dim=int(w.shape[1]), latent_dim=int(w.shape[0]))
    sae.load_state_dict(sd)
    return sae.eval().to(device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acts-dir", required=True)
    ap.add_argument("--sae-template", default=None,
                    help="Path with '{layer}' placeholder (e.g. .../sae_{layer}/sae/sae.pt). "
                         "Omit to skip z.")
    ap.add_argument("--layers", nargs="+", default=LAYERS)
    ap.add_argument("--families", nargs="+", default=FAMILIES)
    ap.add_argument("--eps", default="0.004", help="FGSM ε recorded in displacement.csv.")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    acts_dir, out = Path(args.acts_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    t0 = time.time()

    saes = {}
    if args.sae_template:
        for L in args.layers:
            p = Path(args.sae_template.format(layer=L))
            saes[L] = load_sae(p, dev)
            hb(f"SAE {L}: {p}")

    x = {L: {} for L in args.layers}
    z = {L: {} for L in args.layers}
    labels, file_order = {}, {}
    for fam in args.families:
        files = sorted(f for f in (acts_dir / fam).glob("*.pt") if f.name != "latents_all.pt")
        if not files:
            raise RuntimeError(f"no activations in {acts_dir / fam}")
        file_order[fam] = [f.name for f in files]
        xs = {L: [] for L in args.layers}
        zs = {L: [] for L in args.layers}
        lbl = []
        for i, f in enumerate(files):
            d = torch.load(f, map_location="cpu", weights_only=False)
            lbl.append(d["labels"])
            for L in args.layers:
                a = d[pick_layer_key(d, L)].float()
                xs[L].append(a.mean(dim=1))
                if L in saes:
                    with torch.no_grad():
                        _, lat = saes[L](a.to(dev), return_latent=True)
                    zs[L].append(lat.mean(dim=1).cpu())
            del d
            if i % 10 == 0:
                hb(f"{fam}: {i + 1}/{len(files)} files ({time.time() - t0:.0f}s)")
        labels[fam] = torch.cat(lbl).numpy()
        for L in args.layers:
            x[L][fam] = torch.cat(xs[L]).numpy()
            if L in saes:
                z[L][fam] = torch.cat(zs[L]).numpy()
        hb(f"{fam}: n={len(labels[fam])} done ({time.time() - t0:.0f}s)")

    # Label-vector alignment across families (rows = same source images).
    ref = labels["clean"]
    label_alignment = {f: bool(np.array_equal(ref, labels[f])) for f in args.families}

    # Per-layer caches (gitignored) — the P1 driver's x / z inputs.
    for L in args.layers:
        payload = {"labels": labels, "file_order": file_order,
                   "x": x[L], "z": z[L] if L in saes else None}
        torch.save(payload, out / f"reps_{L}.pt")

    # Per-example ‖Δx‖ (compute_displacement arithmetic: float32 mean over tokens, L2).
    pert = [f for f in args.families if f != "clean"]
    rows = []
    for L in args.layers:
        xc = torch.from_numpy(x[L]["clean"])
        for fam in pert:
            xp = torch.from_numpy(x[L][fam])
            dx = (xp - xc).norm(dim=1).numpy()
            xcn = xc.norm(dim=1).numpy()
            eps = args.eps if fam == "fgsm" else ""
            for i in range(len(dx)):
                rows.append([i, fam, eps, L, float(dx[i]), float(xcn[i]), int(labels[fam][i])])
    with (out / "displacement.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source_idx", "family", "eps", "layer", "dx_norm", "x_clean_norm", "label"])
        w.writerows(rows)

    meta = {
        "acts_dir": str(acts_dir),
        "sae_template": args.sae_template,
        "layers": args.layers,
        "families": args.families,
        "n_per_family": {f: int(len(labels[f])) for f in args.families},
        "label_alignment_vs_clean": label_alignment,
        "label_alignment_ok": all(label_alignment.values()),
        "file_order_identical_across_families": len({tuple(v) for v in file_order.values()}) == 1,
        "device": str(dev),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "reduce_meta.json").write_text(json.dumps(meta, indent=2))
    hb(f"DONE label_alignment_ok={meta['label_alignment_ok']} ({meta['elapsed_s']}s)")


if __name__ == "__main__":
    main()

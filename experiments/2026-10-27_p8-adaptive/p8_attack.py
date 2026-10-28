#!/usr/bin/env python3
"""P8 — adaptive APGD against the fold probes, one seed × one cell × one ε (GPU).

Objective CE − λ·logit_probe, success = wrong label ∧ logit < τ (JOURNAL_V3 §8c +
amendment). λ runs sequentially (0.1 → 1 → 10) on the images not yet successful; each
image is attacked by the probe of the fold where it is held out (p8_probes.py).

Image order reproduces ``generate_attacks`` exactly (set_seed → get_dataloaders →
load_model → iterate, with NO other RNG draw in between — the SAE is built before
set_seed, since nn.Linear init would shift the loader permutation). Position in the P7
reps: ``collect_activations`` renumbers attack files over sorted(glob) and ``reduce_acts``
concatenates activation files in sorted order again, so attack batch i lands in block
rank(f"batch_{rank(f'batch_{i}.pt')}.pt") (double sorted-glob map; verified 50/50 batches
by label vector on seed 42). The label vector is asserted at every batch (JOURNAL_V3 §1
rule 6).

Writes ``per_example.csv`` (one row per source), ``feats.pt`` (x/z features of clean and
adversarial images, by source position) and ``timings.json``. Outcome rates are NOT
computed here.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from adv_interp.attacks.adaptive import ProbeObjective
from adv_interp.attacks.apgd import apgd_attack
from adv_interp.config import load_config
from adv_interp.data.datamodules import get_dataloaders
from adv_interp.models.hooks import register_activation_hooks
from adv_interp.models.vision_models import load_model
from adv_interp.sae.autoencoder import SparseAutoencoder
from adv_interp.utils.seed import set_seed

LAYER = "encoder.layers.encoder_layer_10.mlp"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def hb(msg: str) -> None:
    print(f"===[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_sae(path: Path, device) -> SparseAutoencoder:
    sd = torch.load(path, map_location="cpu", weights_only=False)
    w = sd["encoder.weight"]
    sae = SparseAutoencoder(input_dim=int(w.shape[1]), latent_dim=int(w.shape[0]))
    sae.load_state_dict(sd)
    sae = sae.eval().to(device)
    for p in sae.parameters():
        p.requires_grad_(False)
    return sae


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cell", choices=["x", "z"], required=True)
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    ap.add_argument("--n-iter", type=int, default=100)
    ap.add_argument("--probes-dir", required=True, type=Path)
    ap.add_argument("--sae", required=True, type=Path, help="seed's clean-only SAE at mlp_10")
    ap.add_argument("--max-batches", type=int, default=50)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    cfg = load_config(args.config, model=args.model_config)
    assert int(cfg.seed) == args.seed, f"config seed {cfg.seed} != --seed {args.seed}"
    dev0 = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sae = load_sae(args.sae, dev0)            # BEFORE set_seed: its init draws RNG
    set_seed(cfg.seed)
    train_loader, _ = get_dataloaders(cfg)
    model = load_model(cfg.model).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    sae = sae.to(dev)
    P = torch.load(args.probes_dir / f"probes_{args.cell}.pt", weights_only=False)
    to = lambda k: P[k].to(dev)
    coef, mean, scale, icpt, tau = to("coef"), to("mean"), to("scale"), to("intercept"), to("tau")
    fold_of, p7_labels = P["fold_of_source"], P["labels"]
    order = P["file_order"]
    rank = {name: k for k, name in enumerate(order)}
    mean_t, std_t = MEAN.to(dev), STD.to(dev)

    feat_acts, feat_handles = register_activation_hooks(model, [LAYER])  # detached, for features

    @torch.no_grad()
    def evaluate(xn):
        feat_acts.clear()
        logits = model(xn)
        a = feat_acts[LAYER].float()
        return logits, a.mean(1), F.relu(sae.encoder(a)).mean(1)

    def cell_score(xf, zf, idx_fold):
        f = xf if args.cell == "x" else zf
        return (((f - mean[idx_fold]) / scale[idx_fold]) * coef[idx_fold]).sum(-1) + icpt[idx_fold]

    rows, feats = [], {"x_clean": {}, "z_clean": {}, "x_adv": {}, "z_adv": {}}
    t_start = time.time()
    n_disagree = 0
    for bi, (images, labels) in enumerate(train_loader):
        if bi >= args.max_batches:
            break
        tb = time.time()
        b = len(labels)
        pos = torch.arange(b) + rank[f"batch_{rank[f'batch_{bi}.pt']}.pt"] * b
        assert torch.equal(p7_labels[pos].cpu(), labels.cpu()), f"label join failed at batch {bi}"
        x, y = images.to(dev), labels.to(dev)
        k = fold_of[pos].to(dev)
        lc, xf_c, zf_c = evaluate(x)
        s_clean = cell_score(xf_c, zf_c, k)

        final = x.clone()
        lam_succ = torch.zeros(b, device=dev)
        remaining = torch.ones(b, dtype=torch.bool, device=dev)
        for li, lam in enumerate(args.lams):
            idx = remaining.nonzero().flatten()
            if idx.numel() == 0:
                break
            torch.manual_seed(args.seed * 1_000_003 + bi * 31 + li)
            obj = ProbeObjective(model, LAYER, weight=coef[k[idx]], bias=icpt[k[idx]],
                                 feat_mean=mean[k[idx]], feat_std=scale[k[idx]], lam=lam,
                                 tau=tau[k[idx]], sae=sae if args.cell == "z" else None)
            adv = apgd_attack(model, x[idx], y[idx], args.eps, objective=obj, n_iter=args.n_iter)
            obj.remove()
            final[idx] = adv
            la, xf_a, zf_a = evaluate(adv)
            succ = (la.argmax(1) != y[idx]) & (cell_score(xf_a, zf_a, k[idx]) < tau[k[idx]])
            lam_succ[idx[succ]] = lam
            remaining[idx[succ]] = False

        la, xf_a, zf_a = evaluate(final)
        s_adv = cell_score(xf_a, zf_a, k)
        succ_eval = (la.argmax(1) != y) & (s_adv < tau[k])
        # Compares two no-grad re-evaluations: per λ stage (subset) vs final (full batch).
        # It does NOT see apgd_attack's internal success flag (computed with grad, where
        # attention may take a numerically different path); it bounds batch-composition
        # effects only. ASR_adapt uses `success` (full-batch no-grad = deployed probe).
        n_disagree += int((succ_eval != (lam_succ > 0)).sum())
        linf = ((final * std_t + mean_t) - (x * std_t + mean_t)).flatten(1).abs().amax(1)
        for r in range(b):
            p = int(pos[r])
            rows.append({"source_pos": p, "batch": bi, "row": r, "label": int(y[r]),
                         "fold": int(k[r]), "clean_correct": bool(lc[r].argmax() == y[r]),
                         "pred_adv": int(la[r].argmax()), "s_clean": float(s_clean[r]),
                         "s_adv": float(s_adv[r]), "tau": float(tau[k[r]]),
                         "lam_success": float(lam_succ[r]), "success": bool(succ_eval[r]),
                         "linf_pix": float(linf[r])})
            feats["x_clean"][p], feats["z_clean"][p] = xf_c[r].cpu(), zf_c[r].cpu()
            feats["x_adv"][p], feats["z_adv"][p] = xf_a[r].cpu(), zf_a[r].cpu()
        hb(f"seed={args.seed} cell={args.cell} eps={args.eps} batch {bi + 1}/{args.max_batches} "
           f"({time.time() - tb:.0f}s)")
    for h in feat_handles:
        h.remove()

    args.out.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: r["source_pos"])
    with (args.out / "per_example.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    srt = sorted(feats["x_clean"])
    torch.save({"source_pos": torch.tensor(srt),
                **{kk: torch.stack([v[p] for p in srt]) for kk, v in feats.items()}},
               args.out / "feats.pt")
    (args.out / "timings.json").write_text(json.dumps({
        "seed": args.seed, "cell": args.cell, "eps": args.eps, "lams": args.lams,
        "n": len(rows), "total_s": round(time.time() - t_start, 1),
        "success_flag_disagreements": n_disagree,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}, indent=2))
    hb(f"DONE n={len(rows)} ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()

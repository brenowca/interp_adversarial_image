#!/usr/bin/env python3
"""Stage 1 — run the minimal-displacement CW attack over the reused E7 clean images.

Reads the SAME 1600 CIFAR source images used by E7 (2026-07-21_cw-attack) as saved
attack batches, runs ``attacks.cw_min_displacement`` per chunk, and writes:

  <out>/gen/attacks/clean/batch_*.pt        symlinks to the reused clean batches
                                            (identical FILE NAMES ⇒ identical
                                            sorted() order downstream ⇒ pairing)
  <out>/gen/attacks/cw_mindisp/batch_*.pt   the per-image floor candidates
  <out>/attack_records.csv                  per-image floor bookkeeping
  <out>/pareto_trace.csv                    (‖Δx‖, ASR, AUC) along the c search
  <out>/attack_meta.json                    params, timing, throughput

Everything here is bookkeeping produced BY the attacker; the citable ‖Δx‖ and AUC
are recomputed downstream by the canonical CLIs (compute_displacement /
grouped_cv_auc) from collected activations. ``analyze.py`` cross-checks the two.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from adv_interp.attacks.cw_min_displacement import cw_min_displacement
from adv_interp.config import load_config
from adv_interp.detection.evaluation import grouped_cv_auc
from adv_interp.models.vision_models import load_model
from adv_interp.utils.seed import set_seed

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1)


def hb(msg: str) -> None:
    print(f"===[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean-dir", required=True, help="Reused clean attack batches (E7).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-config", dest="model_config", required=True)
    ap.add_argument("--target-layer", required=True,
                    help="Explicit layer whose ‖Δx‖ is minimized (first-key bug guard).")
    ap.add_argument("--max-batches", type=int, default=50)
    ap.add_argument("--steps", type=int, default=200, help="inner Adam steps")
    ap.add_argument("--binary-search-steps", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--c-init", type=float, default=1.0)
    ap.add_argument("--kappa", type=float, default=0.0)
    ap.add_argument("--chunk-size", type=int, default=32,
                    help="images optimized at once (GPU throughput knob; does NOT "
                         "change the on-disk batch layout)")
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "gen" / "attacks" / "clean").mkdir(parents=True, exist_ok=True)
    (out / "gen" / "attacks" / "cw_mindisp").mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config, model=args.model_config)
    set_seed(getattr(cfg, "seed", 42))
    model = load_model(cfg.model)
    model.eval()
    device = next(model.parameters()).device
    hb(f"model on {device}; target_layer={args.target_layer}")

    clean_dir = Path(args.clean_dir)
    # sorted() — NOT numeric order — because every downstream stage concatenates with
    # sorted(glob(...)). Same names in both dirs ⇒ same permutation ⇒ paired rows.
    files = sorted(clean_dir.glob("batch_*.pt"))[: args.max_batches]
    if not files:
        raise RuntimeError(f"no batch_*.pt under {clean_dir}")
    hb(f"{len(files)} clean batch files (sorted order): {[f.name for f in files[:5]]}...")

    images, labels, file_of_row, idx_in_file = [], [], [], []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        images.append(d["images"].float())
        labels.append(d["labels"])
        file_of_row += [f.name] * len(d["labels"])
        idx_in_file += list(range(len(d["labels"])))
        # mirror the clean subset so downstream sees matching file sets
        link = out / "gen" / "attacks" / "clean" / f.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(f.resolve())
    sizes = [len(t) for t in labels]
    images_all = torch.cat(images, 0)
    labels_all = torch.cat(labels, 0)
    n = len(labels_all)
    hb(f"n={n} images, per-file sizes {sizes[:3]}... device={device}")

    steps_total = args.steps * args.binary_search_steps
    adv_all = torch.empty_like(images_all)
    rec = {k: np.zeros(n) for k in
           ("dx_floor", "dx_returned", "c_best", "margin_best", "n_success_steps")}
    success_all = np.zeros(n, dtype=bool)
    trace_h: list[list[torch.Tensor]] = [[] for _ in range(args.binary_search_steps)]
    trace_dx: list[list[torch.Tensor]] = [[] for _ in range(args.binary_search_steps)]
    trace_ok: list[list[torch.Tensor]] = [[] for _ in range(args.binary_search_steps)]
    trace_c: list[list[torch.Tensor]] = [[] for _ in range(args.binary_search_steps)]
    h_clean_all: list[torch.Tensor] = []

    t0 = time.time()
    done = 0
    for start in range(0, n, args.chunk_size):
        stop = min(start + args.chunk_size, n)
        x = images_all[start:stop].to(device)
        y = labels_all[start:stop].to(device)
        res = cw_min_displacement(
            model, x, y, target_layer=args.target_layer,
            steps=args.steps, binary_search_steps=args.binary_search_steps,
            lr=args.lr, c_init=args.c_init, kappa=args.kappa,
            record_trace=not args.no_trace,
        )
        adv_all[start:stop] = res["adv"].cpu()
        success_all[start:stop] = res["success"].cpu().numpy()
        rec["dx_floor"][start:stop] = res["dx_floor"].cpu().numpy()
        rec["dx_returned"][start:stop] = res["dx_returned"].cpu().numpy()
        rec["c_best"][start:stop] = res["c_best"].cpu().numpy()
        rec["margin_best"][start:stop] = res["margin_best"].cpu().numpy()
        rec["n_success_steps"][start:stop] = res["n_success_steps"].cpu().numpy()
        h_clean_all.append(res["h_clean"].cpu())
        for k, entry in enumerate(res.get("trace", [])):
            trace_h[k].append(entry["h"])
            trace_dx[k].append(entry["dx"])
            trace_ok[k].append(entry["success"])
            trace_c[k].append(entry["c"])

        done = stop
        el = time.time() - t0
        rate = done / el
        hb(f"chunk {start}-{stop} | {done}/{n} imgs | {el/60:.1f} min elapsed | "
           f"{rate*60:.1f} img/min | ETA {((n-done)/rate)/60:.1f} min | "
           f"ASR so far {success_all[:done].mean():.3f}")

    wall = time.time() - t0
    hb(f"attack done in {wall/60:.1f} min ({steps_total} fwd+bwd/image)")

    # ---- write adversarial batches with the SAME file names as clean ----
    off = 0
    for f, size in zip(files, sizes):
        # .clone() is load-bearing: torch.save on a SLICE serializes the whole underlying
        # storage, so each 19 MB batch would be written as a 963 MB file (45 GB per run).
        torch.save(
            {"images": adv_all[off:off + size].clone(),
             "labels": labels_all[off:off + size].clone()},
            out / "gen" / "attacks" / "cw_mindisp" / f.name,
        )
        off += size
    written = sorted(p.name for p in (out / "gen" / "attacks" / "cw_mindisp").glob("*.pt"))
    expected = sorted(f.name for f in files)
    if written != expected:
        raise RuntimeError(f"file-name mismatch clean vs adversarial: {expected} vs {written}")
    hb(f"wrote {len(written)} adversarial batches (names match clean exactly)")

    # ---- realized input distortion (pixel + normalized space) ----
    c01 = (images_all * STD + MEAN).clamp(0, 1)
    a01 = (adv_all * STD + MEAN)
    box_min, box_max = float(a01.min()), float(a01.max())
    l2_pix = (a01 - c01).flatten(1).norm(dim=1).numpy()
    l2_norm = (adv_all - images_all).flatten(1).norm(dim=1).numpy()
    linf_pix = (a01 - c01).flatten(1).abs().max(dim=1).values.numpy()

    with (out / "attack_records.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row_idx", "file", "idx_in_file", "label", "success",
                    "n_success_steps", "c_best", "margin_best",
                    "dx_floor_internal", "dx_returned_internal",
                    "input_l2_pixel", "input_l2_normalized", "input_linf_pixel"])
        for i in range(n):
            w.writerow([i, file_of_row[i], idx_in_file[i], int(labels_all[i]),
                        int(success_all[i]), int(rec["n_success_steps"][i]),
                        f"{rec['c_best'][i]:.6g}", f"{rec['margin_best'][i]:.6g}",
                        f"{rec['dx_floor'][i]:.6g}", f"{rec['dx_returned'][i]:.6g}",
                        f"{l2_pix[i]:.6g}", f"{l2_norm[i]:.6g}", f"{linf_pix[i]:.6g}"])
    hb(f"wrote attack_records.csv ({n} rows, ASR={success_all.mean():.4f})")

    # ---- frontier: (‖Δx‖, ASR, AUC) at each binary-search step, free of extra compute ----
    if not args.no_trace:
        h_clean = torch.cat(h_clean_all, 0).numpy()
        rows = []
        for k in range(args.binary_search_steps):
            h_k = torch.cat(trace_h[k], 0).numpy()
            dx_k = torch.cat(trace_dx[k], 0).numpy()
            ok_k = torch.cat(trace_ok[k], 0).numpy().astype(bool)
            c_k = torch.cat(trace_c[k], 0).numpy()
            X = np.concatenate([h_clean, h_k], 0)
            yv = np.concatenate([np.zeros(n), np.ones(n)])
            g = np.concatenate([np.arange(n), np.arange(n)])
            auc_all = grouped_cv_auc(X, yv, g)["roc_auc_mean"]
            if ok_k.sum() >= 10:
                Xs = np.concatenate([h_clean[ok_k], h_k[ok_k]], 0)
                ys = np.concatenate([np.zeros(ok_k.sum()), np.ones(ok_k.sum())])
                gs = np.concatenate([np.arange(n)[ok_k], np.arange(n)[ok_k]])
                auc_succ = grouped_cv_auc(Xs, ys, gs)["roc_auc_mean"]
            else:
                auc_succ = float("nan")
            dx_ok = dx_k[ok_k]
            rows.append({
                "search_step": k,
                "c_median": float(np.median(c_k)),
                "n_success": int(ok_k.sum()),
                "asr": float(ok_k.mean()),
                "dx_mean_success": float(np.mean(dx_ok)) if dx_ok.size else float("nan"),
                "dx_median_success": float(np.median(dx_ok)) if dx_ok.size else float("nan"),
                "auc_x_all": auc_all,
                "auc_x_success_only": auc_succ,
                "n_auc_all": 2 * n,
                "n_auc_success": int(2 * ok_k.sum()),
            })
            hb(f"trace step {k}: c~{rows[-1]['c_median']:.4g} ASR={rows[-1]['asr']:.3f} "
               f"dx_mean={rows[-1]['dx_mean_success']:.4f} AUC(x)={auc_all:.4f}")
        with (out / "pareto_trace.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        hb(f"wrote pareto_trace.csv ({len(rows)} steps)")

    meta = {
        "clean_dir": str(clean_dir.resolve()),
        "n_images": n,
        "n_batch_files": len(files),
        "target_layer": args.target_layer,
        "attack": {
            "name": "cw_min_displacement",
            "objective": "min ||h_L(x') - h_L(x)||_2^2 + c * max(margin, -kappa)",
            "steps": args.steps, "binary_search_steps": args.binary_search_steps,
            "lr": args.lr, "c_init": args.c_init, "kappa": args.kappa,
            "chunk_size": args.chunk_size,
            "fwd_bwd_per_image": steps_total,
        },
        "timing": {
            "wall_seconds": wall,
            "images_per_minute": n / (wall / 60.0),
            "seconds_per_image_per_1000_steps": (wall / n) / steps_total * 1000,
        },
        "asr_internal": float(success_all.mean()),
        "pixel_box_check": {"min": box_min, "max": box_max,
                            "in_unit_box": bool(box_min >= -1e-5 and box_max <= 1 + 1e-5)},
        "input_l2_pixel_mean": float(l2_pix.mean()),
        "input_l2_normalized_mean": float(l2_norm.mean()),
    }
    (out / "attack_meta.json").write_text(json.dumps(meta, indent=2))
    hb("wrote attack_meta.json")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()

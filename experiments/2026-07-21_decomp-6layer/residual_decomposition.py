#!/usr/bin/env python3
"""Parte A do experimento 2026-06-22_sae-residual-decomp.

Decompõe a ativação de cada camada em representações e mede, para cada uma, a
AUC de um detector clean-vs-adversarial. Testa H-resíduo: o sinal detectável
vive no resíduo off-manifold r = x - x_hat, não nos latents z.

Reusa artefatos CONGELADOS no disco (raw activations + sae.pt de experimentos
upstream). NÃO re-treina o SAE, NÃO roda o modelo, NÃO regenera ataques.
CPU puro. Rodar via `srun --pty` (não no login node — guardrail 5).

Representações por imagem (após mean-pool sobre tokens, igual ao detector):
  x      = mean_tok(ativação)          (768)  — teto
  z      = mean_tok(ReLU(enc(x_tok)))  (1024) — o que o projeto usou (= input do detector)
  x_hat  = dec(z)                      (768)  — on-manifold (dec linear ⇒ = mean_tok(dec(latent)))
  r      = x - x_hat                   (768)  — off-manifold
  r_norm = ||r||_2                     (1)    — controle de magnitude pura
  x_hat_norm = ||x_hat||_2             (1)    — controle escalar
  z_l1   = ||z||_1                     (1)    — controle escalar

Saída: outputs/decomposition_metrics.csv (+ outputs/auc_vs_fve.png se matplotlib).
Cada linha: layer, task, representation, roc_auc, pr_auc, n_train, n_test, fve.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from adv_interp.detection.evaluation import grouped_cv_auc
from adv_interp.sae.autoencoder import SparseAutoencoder

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]  # experiments/<slug>/.. /.. = repo root


def setup_logger(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("residual_decomp")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(out_dir / "residual_decomposition.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def resolve(p: str) -> Path:
    """Resolve a params path (relative to repo root) to absolute."""
    pp = Path(p)
    return pp if pp.is_absolute() else (REPO_ROOT / pp)


def pick_layer_key(d: dict, layer_name: str) -> str:
    """Select the activation key matching the layer (handles 2-key mlp_10 files)."""
    # layer_name like "mlp_10" -> match substring "encoder_layer_10."
    num = layer_name.split("_")[-1]
    want = f"encoder_layer_{num}."
    keys = [k for k in d if k != "labels"]
    matches = [k for k in keys if want in k]
    if len(matches) == 1:
        return matches[0]
    if len(keys) == 1:
        return keys[0]
    if matches:
        return matches[0]
    raise KeyError(f"No activation key for {layer_name} in {list(d)}")


def load_source_activations(src_dir: Path, layer_name: str) -> torch.Tensor:
    """Load + concat all batch_*.pt from a source dir as (N, 197, 768)."""
    files = sorted(f for f in src_dir.glob("*.pt") if f.name != "latents_all.pt")
    if not files:
        raise RuntimeError(f"No .pt activations in {src_dir}")
    chunks = []
    for f in files:
        data = torch.load(f, map_location="cpu", weights_only=False)
        key = pick_layer_key(data, layer_name)
        chunks.append(data[key].float())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def build_representations(acts: torch.Tensor, sae: SparseAutoencoder) -> dict:
    """acts: (N, 197, 768) -> per-image representations matching the detector."""
    # SAE acts on last dim (per-token); pool over tokens (mean) like the detector.
    recon_tok, latent_tok = sae(acts, return_latent=True)  # (N,197,768),(N,197,1024)
    x = acts.mean(dim=1)            # (N, 768)
    z = latent_tok.mean(dim=1)      # (N, 1024)  == detector input
    x_hat = recon_tok.mean(dim=1)   # (N, 768)   == dec(z) since dec is linear
    r = x - x_hat                   # (N, 768)
    reps = {
        "x": x.numpy(),
        "z": z.numpy(),
        "x_hat": x_hat.numpy(),
        "r": r.numpy(),
        "r_norm": r.norm(dim=1, keepdim=True).numpy(),
        "x_hat_norm": x_hat.norm(dim=1, keepdim=True).numpy(),
        "z_l1": z.abs().sum(dim=1, keepdim=True).numpy(),
    }
    return reps


def load_sae(sae_path: Path, arch: dict) -> SparseAutoencoder:
    sae = SparseAutoencoder(
        input_dim=int(arch["input_dim"]),
        latent_dim=int(arch["latent_dim"]),
        sparsity_coeff=float(arch.get("sparsity_coeff", 0.1)),
    )
    sae.load_state_dict(torch.load(sae_path, map_location="cpu", weights_only=True))
    sae.eval()
    return sae


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", default=str(EXP_DIR / "params.yaml"))
    ap.add_argument("--out", default=str(EXP_DIR / "outputs"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    logger = setup_logger(out_dir)
    params = yaml.safe_load(Path(args.params).read_text())

    dec = params["decomposition"]
    arch = params["sae_arch"]
    rep_names = [r for r in dec["representations"]]
    n_splits = int(dec["detector"].get("n_splits", 5))
    t0 = time.time()

    rows = []
    csv_path = out_dir / "decomposition_metrics.csv"

    def flush_csv():
        """Persist accumulated rows now, so a walltime cut keeps completed tasks
        (the per-task grouped-CV is expensive in the non-saturated regime)."""
        if not rows:
            return
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    for layer in params["layers"]:
        name = layer["name"]
        act_dir = resolve(layer["activations"])
        sae_path = resolve(layer["sae"])
        fve = layer.get("fve")
        logger.info("=== layer %s | fve=%s | %s", name, fve, act_dir)

        # discover sources (subdirs): clean + adversarial/benign families
        sources = sorted(p.name for p in act_dir.iterdir() if p.is_dir())
        if "clean" not in sources:
            logger.warning("layer %s: no 'clean' source, skipping", name)
            continue
        others = [s for s in sources if s != "clean"]
        # Gap-critical tasks first (fgsm + matched benigns), so a walltime cut still
        # yields the x-vs-z gap; control (ctrl_*) and stego run last.
        def _prio(s):
            if s == "fgsm":
                return 0
            if s.startswith("benign_"):
                return 1
            if s == "stego":
                return 2
            return 3
        adv_sources = sorted(others, key=lambda s: (_prio(s), s))
        logger.info("  sources: clean + %s", adv_sources)

        sae = load_sae(sae_path, arch)

        # build per-image representations once per source
        reps_by_source = {}
        for s in sources:
            acts = load_source_activations(act_dir / s, name)
            reps_by_source[s] = build_representations(acts, sae)
            logger.info("  built reps for %-22s n=%d (%.0fs)",
                        s, acts.shape[0], time.time() - t0)

        clean = reps_by_source["clean"]
        for adv in adv_sources:
            advr = reps_by_source[adv]
            task = f"clean_vs_{adv}"
            n_clean = clean["x"].shape[0]
            n_adv = advr["x"].shape[0]
            # label 0=clean 1=adv; group = source-image id, shared so clean_i and
            # adv_i never split across folds (no identity leakage).
            y = np.concatenate([np.zeros(n_clean), np.ones(n_adv)])
            groups = np.concatenate([np.arange(n_clean), np.arange(n_adv)])
            for rep in rep_names:
                X = np.concatenate([clean[rep], advr[rep]], axis=0)
                res = grouped_cv_auc(X, y, groups, n_splits=n_splits)
                rows.append({
                    "layer": name, "task": task, "representation": rep,
                    "roc_auc": round(res["roc_auc_mean"], 4),
                    "roc_auc_std": round(res["roc_auc_std"], 4),
                    "pr_auc": round(res["pr_auc_mean"], 4),
                    "n_folds": res["n_splits"], "n": res["n"], "fve": fve,
                })
            flush_csv()  # persist after every task (crash/timeout-safe)
            fg = next((r["roc_auc"] for r in rows
                       if r["task"] == "clean_vs_fgsm" and r["representation"] == "x"), None)
            zg = next((r["roc_auc"] for r in rows
                       if r["task"] == "clean_vs_fgsm" and r["representation"] == "z"), None)
            logger.info("  %s done (%.0fs; fgsm x=%s z=%s)", task, time.time() - t0, fg, zg)

    flush_csv()
    logger.info("wrote %s (%d rows, %.0fs total)", csv_path, len(rows), time.time() - t0)

    # H2 gap per representation (per layer): AUC(fgsm) - max AUC(benign families)
    _log_gaps(rows, logger)

    # optional plot
    _maybe_plot(rows, out_dir, logger)


def _log_gaps(rows, logger) -> None:
    by = {}
    for r in rows:
        by.setdefault((r["layer"], r["representation"]), {})[r["task"]] = r["roc_auc"]
    logger.info("---- H2 gap (AUC(fgsm) - max AUC(benign)) per layer/representation ----")
    for (layer, rep), d in sorted(by.items()):
        fgsm = d.get("clean_vs_fgsm")
        benign = [v for k, v in d.items() if k.startswith("clean_vs_benign")]
        if fgsm is not None and benign:
            logger.info("  %-7s %-11s gap=%+.4f (fgsm=%.3f maxben=%.3f)",
                        layer, rep, fgsm - max(benign), fgsm, max(benign))


def _maybe_plot(rows, out_dir: Path, logger) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        logger.warning("matplotlib unavailable, skipping plot (%s)", e)
        return
    tasks = sorted({r["task"] for r in rows})
    reps = ["x", "z", "x_hat", "r", "r_norm"]
    fig, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 5), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for rep in reps:
            pts = [(r["fve"], r["roc_auc"]) for r in rows
                   if r["task"] == task and r["representation"] == rep and r["fve"] is not None]
            pts.sort()
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, marker="o", label=rep)
        ax.set_xlabel("SAE FVE (qualidade reconstrução)")
        ax.set_ylabel("ROC-AUC (held-out)")
        ax.set_title(task)
        ax.axhline(0.5, ls="--", c="gray", lw=0.8)
        ax.legend()
    fig.tight_layout()
    png = out_dir / "auc_vs_fve.png"
    fig.savefig(png, dpi=120)
    logger.info("wrote %s", png)


if __name__ == "__main__":
    main()

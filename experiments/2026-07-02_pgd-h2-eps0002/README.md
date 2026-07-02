# 2026-07-02_pgd-h2-eps0002 — Fase 5.1a: PGD H2 matched-L2 (non-saturated)

PGD H2 analog of H2-v2, in PGD's non-saturated regime (**ε=0.002**, detector AUC(z)≈0.83
from the H1 sweep; ε=0.004 is already near-saturated at 0.97). Reuses the ε=0.002
clean-only SAE + clean/pgd/stego latents from the PGD H1 sweep (job 798796).

## Matched-L2 foil
PGD ε=0.002 per-image L2 = **3.06** (measured). Matched benigns @L2≈3.06: gaussian_noise
(σ=0.0018), gaussian_blur (σ=0.65), random_dropout (p=1.4e-5). **jpeg excluded** — JPEG's
compression floor (~5.9 L2 @quality 97) can't reach 3.06, so it can't be a matched foil at
this norm (reported, not gated). Control benigns @L2≈20.5 → ctrl_* (context). Stego reused.

## Gate
`gap = AUC(pgd@0.002) − max AUC(benign matched@3.06)` over the 3 matched benigns; frozen
thresholds (gap>0.3 ∧ max benign<0.7). ASR/accuracy for pgd + stego.

## Run
```
sbatch experiments/2026-07-02_pgd-h2-eps0002/sbatch/job.sh
```
Reuses SAE/latents (no re-attack, no SAE re-train); ~20-30 min.

## Status
- [ ] submitted / running / done.

# 2026-10-19_apgd-p7 — JOURNAL_V3 P7: APGD-CE at ε=0.004 (pilot stage)

**Question (P7, Breno 2026-10-19, role (a)).** Does the conclusion survive a stronger
attack? APGD-CE (Croce & Hein 2020) at the canonical budget ε=0.004, against matched
benign families, in two arms:

- **Arm L2 — "same budget":** benigns matched to APGD's mean input L2 (H2-v2 protocol).
- **Arm Δx — "equal displacement":** benigns matched to APGD's mean ‖Δx‖ at mlp_10 (E1 protocol).

**What changed vs prior runs.** New attack `src/adv_interp/attacks/apgd.py`
(`apgd_ce_attack`, tests in `tests/test_apgd.py`), wired as `name: apgd` in
`generate_attacks`; config `config/attack/apgd_eps_0004.yaml` (n_iter 100, 1 restart).
The output per image is the max-CE iterate (Algorithm 1's x_max), never the clean image.

## Stage 1 — pilot (this README's scope; outcome-blind)

Seed 42, MAX_BATCHES=50 (n=1600), poti (RTX 4070, E1 seed-42 GPU). Measures ASR /
per-example flips, input L2 + pixel L∞, ‖Δx‖ at 6 layers, same-source check vs E1
seed 42, wall time per stage. **No detector, no SAE.**

### Decision rule (written 2026-10-19, BEFORE the pilot ran)

Per arm: if APGD's mean is within ±20% of the existing target, the arm reuses the
existing benigns; otherwise the benigns are recalibrated to APGD's measured mean.

| Arm | APGD quantity | Existing target (read from file) | Reuse if within ±20% |
|---|---|---|---|
| L2 | mean ‖adv−clean‖₂, normalized space | `2026-06-29_h2-v2-eps0004/.../metrics.json` → `l2_report.fgsm.l2_mean` | H2-v2 `benign_*_l2_0004.yaml` |
| Δx | mean ‖Δx‖ @ mlp_10 | `2026-07-22_h2-matched-dx/outputs/calib/dx_calibration.json` → `fgsm_target_dx` | E1 `benign_*_dx.yaml` |

Applied mechanically by `pilot_summary.py` → `outputs/pilot/seed42/pilot_metrics.json`.

### Freeze status

P7 **frozen 2026-10-19 by Breno** (JOURNAL_V3 §8b): blur widened a priori with fallback; E1 multiseed gate rule; branch B operationalization confirmed.

## Stage 2 — arm-Δx calibration (outcome-blind; Breno OK 2026-10-19)

Bisect the 4 benign knobs so mean ‖Δx‖ @ mlp_10 matches APGD's, with
`2026-07-22_h2-matched-dx/calibrate_dx.py` (E1 driver, generalized in place; defaults
reproduce E1). Rules written BEFORE the calibration ran:

- **Target** = APGD mean ‖Δx‖ on the calibration subset (seed 42, first 12 batches =
  384 images), the E1 convention (E1: 1.994 on 384 vs 2.001 on 1600). Freshly generated
  on poti (same GPU model as the pilot).
- **Blur bounds widened a priori:** kernel_size 11 → 21, σ ≤ 16 (E1: σ ≤ 8). Other
  families keep E1's `DX_BOUNDS`.
- **Fallback (any family):** if realized ‖Δx‖ is outside ±20% of the target, the family
  is `unmatched` in arm Δx — reported, excluded from the gate's max-benign. Nothing else
  is retuned.
- Also reported (no gate): classifier accuracy on each calibrated benign family over the
  384 calibration images, so a content-destroying blur is visible.

## Run

```
SHA=$(git rev-parse HEAD)
sbatch --export=ALL,SOURCE_SHA=$SHA,MAX_BATCHES=2 experiments/2026-10-19_apgd-p7/sbatch/pilot.sh   # smoke
sbatch --export=ALL,SOURCE_SHA=$SHA experiments/2026-10-19_apgd-p7/sbatch/pilot.sh                 # pilot
```

## Status
- [x] smoke (MAX_BATCHES=2) — job 832381, poti4, OK
- [x] pilot seed 42 → `outputs/pilot/seed42/pilot_metrics.json` — job 832382, poti4 (RTX 4070), SHA aa958b7, ~23 min wall
- [x] matching decision per arm (mechanical): arm L2 → reuse H2-v2 benigns; arm Δx → recalibrate to APGD
- [x] arm-Δx calibration → `outputs/calib/dx_calibration.json` — job 832408, poti4, SHA 3bdbdfa, ~8 min; all 4 within tol
- [x] P7 written into JOURNAL_V3.md and frozen by Breno
- [x] 5-seed GPU stage — array 832420, RTX 4070, 2.58 GPU-h
- [x] detect, gate layer mlp_10 (job 832541, poti3) → branch **B**
- [x] detect, exploratory layers (832541 timeout at 386/600 rows → resume 832575, 600/600)

## Results
Source: `outputs/pilot/seed42/pilot_metrics.json` (outcome-blind; no detector).

| Quantity | Value |
|---|---|
| n / clean acc / APGD acc | 1600 / 0.96 / 0.000 |
| ASR (aggregate) / flip rate on clean-correct | 1.000 / 1.000 (1536 flipped) |
| pixel L∞ max (ε=0.004) | 0.0040001 (`linf_ok`) ; unperturbed images: 0 |
| input L2 mean (normalized) | 6.027 vs FGSM ref 6.853 → ratio 0.879 → **within ±20% → reuse H2-v2 benigns** |
| ‖Δx‖ mean @ mlp_10 | 2.738 vs E1 target 1.994 → ratio 1.373 → **outside → recalibrate to 2.738** |
| same sources as E1 seed 42 | labels equal, x_clean_norm diff 0.0 at all 6 layers |
| timings (s) | generate 1321, inputs 25, collect 23, reduce 9 |

Consequence for freeze point (1): E1 blur reached only 1.78 at its search ceiling (σ 7.9998/8.0);
the arm-Δx target is now 2.738, so blur cannot be matched with the current bounds.

### Stage 2 — arm-Δx calibration
Source: `outputs/calib/dx_calibration.json` (outcome-blind). Target (APGD, 384 imgs) = 2.697.

| Family | Knob | Realized ‖Δx‖ | Ratio | Within ±20% | Classifier acc (384) |
|---|---|---|---|---|---|
| clean | — | — | — | — | 0.958 |
| gaussian_noise | σ 0.0622 | 2.698 | 1.00 | yes | 0.885 |
| gaussian_blur (kernel 21) | σ 6.031 | 2.697 | 1.00 | yes | 0.802 |
| jpeg_compression | quality 13 | 2.823 | 1.05 | yes | 0.810 |
| random_dropout | p 0.00996 | 2.696 | 1.00 | yes | 0.880 |

No family is `unmatched`; the fallback was not triggered.

### Stage 3 — confirmatory gate (mlp_10, seeds 42–46)
Source: `outputs/metrics.json` (`gated_cells`, `branch`), per-seed rows in `outputs/p7_cells.csv`.

| Cell | gap mean ± std | mean+2sd / mean−2sd | APGD AUC | max benign AUC (family) | Verdict |
|---|---|---|---|---|---|
| L2 x | 0.077 ± 0.005 | 0.088 / 0.066 | 0.999 | 0.922 (blur) | premium |
| L2 z | 0.271 ± 0.010 | 0.291 / 0.251 | 0.996 | 0.725 (blur) | premium |
| Δx x | −0.001 ± 0.000 | 0.000 / −0.001 | 0.999 | 1.000 (noise) | no-premium |
| Δx z | −0.003 ± 0.001 | −0.000 / −0.005 | 0.996 | 0.999 (noise) | no-premium |

**Branch B.** Original H2 gate (reported only) fails in all 20 seed-cells. Ceiling flag: arm-Δx
max-benign AUC is saturated (≥ 0.999).

### Exploratory layers (not gated; `"exploratory": true` in `outputs/metrics.json`)
x only — z is `invalid-SAE` at mlp_0/3/6/9 (FVE < 0.9, all seeds) and at mlp_11 (dead > 0.30 in seeds 42/44/45).

| Layer | L2 x: gap (verdict) | L2 x: APGD / max benign | Δx x: gap (verdict) | Δx x: APGD / max benign |
|---|---|---|---|---|
| mlp_0 | −0.000 (no-premium) | 1.000 / 1.000 | −0.000 (no-premium) | 1.000 / 1.000 |
| mlp_3 | 0.000 (no-premium) | 1.000 / 1.000 | 0.000 (no-premium) | 1.000 / 1.000 |
| mlp_6 | 0.043 (ambiguous) | 1.000 / 0.956 | −0.000 (no-premium) | 1.000 / 1.000 |
| mlp_9 | 0.144 (premium) | 0.998 / 0.855 | −0.002 (no-premium) | 0.998 / 1.000 |
| mlp_11 | 0.077 (premium) | 0.999 / 0.922 | −0.001 (no-premium) | 0.999 / 1.000 |

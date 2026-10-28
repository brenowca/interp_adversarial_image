# JOURNAL_V3.md — Journal revision plan for "Magnitude, Not Meaning"

**Status:** current frontier (supersedes `CLAUDE.md` §7 "2026-07-02" and `PLAN.md` Fase 5).
**Created:** 2026-10-07 by Breno with his vault assistant. **This file is self-contained**:
you (the agent on PCAD) cannot see Breno's notes. Everything you need is here, in
`CLAUDE.md`, and in the files cited.

---

## 0. Why this exists

The paper was rejected at AAAI-27 (Phase 1, 2026-09-24). The only visible review is
an AI review. Its six weaknesses were all checked against `main.tex` (paper repo)
and the `metrics.json` files here, and **all were confirmed**. Breno decided on
2026-10-06 to fix them and submit to a **journal** (Qualis A3+). This submission is a
formal PhD requirement: it must be *submitted* before the thesis defense (end of
November 2026). It does not need to be accepted.

The six points below are the plan. Each has a **gate** written **before** running.
Each gate states, for both outcomes, what sentence the paper will say. **There is
no dead-end outcome.** Every branch is publishable. Your job is to execute and
report honestly, not to steer toward a branch.

The weaknesses in one line each:

| # | Weakness (reviewer) | Fixed by |
|---|---|---|
| W1 | §5.3's central claim ("a blur is every bit as suspicious as the attack", "every layer, five seeds") comes from **per-family separate classifiers**. The **single detector** of §6.1 disagrees (matched band: FGSM 0.877, blur 0.206, noise 0.890). | P1 |
| W2 | ΔAUC at matched displacement is measured near the ceiling (FGSM 0.989 `x`, 0.932 `z`). | P4 |
| W3 | "Matched displacement" is a match of **family means at mlp_10** (target 1.994, realized 1.78–2.06), inherited by the other layers. | P3 |
| W4 | Flip rate is reported only for stego. Severe matched benign controls may flip labels. | P2 |
| W5 | "34x input-norm premium" is L∞ (0.137/0.004). In L2 it is ≈ 1.2x (8.39/6.85). | text only |
| W6 | SAE-on-clean reconstruction residual is not a projection on the manifold ("by construction" is wrong). | text only |
| (sugg.) | Native resolution, standardized corruption severities. | P5 |
| (§7) | Open question: benign family matched to the min-displacement floor's input L∞. | P6 |

Text-only fixes (W5, W6, minor items) belong to the paper repo, not here.

---

## 1. Rules specific to this plan (on top of `CLAUDE.md` §1)

1. **Freeze status is binding.** Each point has `Freeze: [TO FREEZE]` or
   `Freeze: [FROZEN YYYY-MM-DD by Breno @ <sha>]`. Only Breno changes that line, by
   commit. **Never run the confirmatory analysis of a point that is `[TO FREEZE]`.**
2. **Before freezing, you MAY do:**
	- step 0
	- implementation, unit tests, and smokes on tiny or synthetic data
	- **outcome-blind diagnostics**: ‖Δx‖ distributions, n per band, SAE health, file inventory
	- reproducing the calibration cell (P1)
	Outcome-blind means not crossing the detector score with families on any non-calibration cell.
3. **Fixed vs exploratory.** Each point lists what is fixed a priori. Anything else
   you compute is **exploratory** and must be labeled as such in `metrics.json` and
   in the README (`"exploratory": true`). Never promote an exploratory number to the
   gate.
4. **Never change a frozen analysis choice after seeing results.** That includes the
   band, representation, family set, aggregation, and metric. If a frozen choice
   turns out to be broken (a bug, not an inconvenient result), stop and flag it in
   `CLUSTER_NOTES.md` as a human pendency.
5. **Stop before interpreting.** Report numbers + which gate branch they satisfy.
   Do not rewrite the paper and do not draft new claims. Breno and his advisors read
   the branch.
6. **Join by label vector, never by file order.** `collect_activations` renumbers
   files over `sorted(glob)`. With ≥ 11 files, block order is permuted relative to
   image and record order (`CLUSTER_NOTES.md`, min-disp section). Every
   per-example join (image ↔ prediction ↔ activation ↔ score) must be validated by
   matching the label vector, and the check must be emitted in `metrics.json`.
7. **Single-detector folds stay grouped by source image.** A benign example is
   scored by the fold model that held out its source image, as in
   `2026-07-22_collapse-e5`. This is a different task from §4's per-family CV. Do
   not replace one with the other.

### Transverse risks to keep visible

- **Heavy artifacts live only on PCAD** (`outputs/runs/`, `work/` are gitignored).
  Step 0 checks they still exist.
- **Source images are from the CIFAR-10 *train* split** (`generate_attacks.py:147,155`
  uses `train_loader`). The head was trained on it (clean acc 0.96). This is a Breno
  decision (declare it or check on val/test). Do not change it on your own.
- **ASR is an aggregate approximation** in `compute_asr.py`, which computes
  (clean_acc − attack_acc)/clean_acc. P2 introduces per-example flips. Use them
  where possible and say which one you report.

---

## 2. Step 0 — inventory (no freeze needed)

**Known state (checked 2026-10-07 over SSH, after the 2026-08-29 disk cleanup —
see `CLUSTER_NOTES.md` 2026-08-29, commits `7c370ff`, `2110def`, `93f3c21`).** The
cleanup deleted activations (`acts/`, `activations/`, `act/`) and cheap attacks
(`atk_*`, `attacks/`) in every experiment, except the keep-set.

| Artifact | Path | State |
|---|---|---|
| E1 activations (seed 42) | `2026-07-22_h2-matched-dx/outputs/runs/acts/` | **DELETED** |
| E1 benign images (dx-matched) | `2026-07-22_h2-matched-dx/outputs/runs/atk_*` | **DELETED** |
| E1 latents + SAEs (seed 42, 6 layers) | `2026-07-22_h2-matched-dx/outputs/runs/{lat,sae}_mlp_*` | present |
| **Activation playground** (seed 42, 6 layers; clean, fgsm, 4 benign) | `2026-07-23_h2-matched-dx-multiseed/outputs/runs/seed42/work/acts/activations/` | present (33 GB), **kept on purpose** |
| Seeds 43–46 | `.../multiseed/outputs/runs/seed4{3..6}/work/` | SAEs + `disp/` + `combined/` only. **No activations, no latents** |
| SAEs (all 105) | as above | present on disk **and in git** (`7c370ff`) |
| CW images `gen/`, min-displacement outputs | `2026-07-25_min-displacement-cw/outputs/full`, `2026-07-21_cw-attack` | present |
| Example batches (1 batch per family, **matched-L2** benigns, not dx-matched) | `2026-08-29_attack-examples/examples/` | present, gitignored, `MANIFEST.sha256` tracked |

**Consequences.**
- **P1, seed 42:** CPU only. `z` comes from the E1 latents. `x` comes from the playground acts.
	- ⚠️ **Verify first** that the playground (multiseed seed 42) is the same data as E1 seed 42: same source images and same benign calibration. The 2026-08-29 notes say clean `batch_0` is byte-identical across multiseed seed 42 and the other experiments. Confirm FGSM and benign families too (label vectors plus a few `sha256`). Also confirm the calibration cell is reproducible from E1 latents.
- **P1, seeds 43–46:** **GPU regeneration for both `x` and `z`** (attacks + activations; latents for `z`). The 2026-07-23 multiseed run took 24–42 min per seed. The `x` vs `z` choice does not change this cost.
- **P2:** the dx-matched benign images must be **regenerated** (GPU, minutes) from the E1 calibration (`2026-07-22_h2-matched-dx/outputs/calib/benign_*_dx.yaml`). The 2026-08-29 example batches are matched-L2, so they do not substitute.
- **P4:** attacks are regenerable from config. **P6:** inputs are intact.

**Still to do in Step 0.**
- [ ] The playground-vs-E1 equivalence check above.
- [ ] Inspect `seed4{3..6}/work/combined/` and `disp/` (what they hold) and list what regenerating one seed needs: job script, params, GPU-h.
- [ ] Record the result in `CLUSTER_NOTES.md` (today's heading) and in the Log (§9).

---

## 3. P1 — Single detector across layers and seeds (fixes W1)

**Freeze:  [FROZEN 2026-10-07 by Breno]** — x and z confirmatory, reading table approved

**Amendment (pre-results, 2026-10-07):** (i) "insufficient" is per layer × seed × rep × family; (ii) seed aggregation uses only sufficient seeds; a layer with < 3 sufficient seeds is insufficient for that family; insufficient layers count against "≥ 4/6"; (iii) a `z` cell whose SAE fails health (FVE < 0.9 or dead > 0.30) is "invalid-SAE", not a verdict; `z` is gated at mlp_10 only (≥ 4/5 seeds), other layers exploratory; the `x`≠`z` reading applies only to healthy-SAE cells.

**Type:** confirmatory. This is the paper's spine.

**Question.** When one clean-vs-FGSM detector (trained per layer) scores the
displacement-matched benign families, do they receive scores comparable to FGSM,
and is that consistent across layers and seeds?

**Existing.**
- `experiments/2026-07-22_collapse-e5` (`collapse_driver.py`, `outputs/collapse_table.csv`, `outputs/metrics.json`) covers only **mlp_10, `z`, seed 42**. Held-out single-detector AUC is 0.9325.
- Per-example ‖Δx‖ for seed 42 at all 6 layers: `experiments/2026-07-22_h2-matched-dx/outputs/displacement.csv`.
- Seeds 43–46 have ‖Δx‖ at mlp_10 only, and no per-example scores (`run_seed.sh:72-80`).
- `main.tex:751-753` (paper repo) notes that the 6-layer sweep is "cheap".

**Calibration cell (done).** `experiments/2026-10-07_p1-calibration-cell/` uses
mlp_10 / `z` / seed 42 / band [1.8, 2.2], already published. Results are in its
`outputs/metrics.json`:
- noise 0.511 (CI 0.464–0.559)
- dropout 0.774
- jpeg 0.861
- blur 0.910
- permutation-null 95th percentile ≈ 0.54
**This cell is excluded from the confirmatory count.**

**Fixed a priori (once frozen).**
- **Units:** 6 layers {mlp_0, 3, 6, 9, 10, 11} × 5 seeds {42..46} × 4 benign families × **2 representations, both confirmatory**:
	- `x`: mean-pooled raw activations
	- `z`: mean-pooled SAE latents
	Each representation gets its own branch (A/B/C below). The headline is then read from the **`x`/`z` reading table**, fixed now so that having two representations does not become two chances at a preferred story.
- **Detector:** standardized logistic regression (LBFGS, max_iter 1000), clean vs FGSM, per layer × seed × rep, grouped 5-fold by source image. Benign examples are scored by the fold model that held out their source.
- **Matched band per layer:** FGSM's interquartile range of ‖Δx‖ at that layer and seed. Report n per family in the band. If any family has n < 100 in a cell, that cell is "insufficient", not a verdict. *(This replaces the fixed [1.8, 2.2], which only makes sense at mlp_10. The calibration cell used [1.8, 2.2].)*
- **Metric:** AUC = P(score_FGSM > score_family) in the band. 95% CI by bootstrap over source images (1000).
- **Verdict per cell (three bands):**
	- `no-premium` if CI upper ≤ 0.60
	- `premium` if CI lower > 0.60
	- `inconclusive` otherwise
- **Consistency per family:** the same verdict in ≥ 4/6 layers (seed-aggregated: verdict of the seed-mean AUC with a bootstrap over seeds × sources) **and** in ≥ 4/5 seeds at mlp_10.

**Branches → paper sentence.**
- **A.** All families `no-premium`, consistent → *"a single attack detector scores matched benign perturbations as highly as the attack, at every layer and seed."* (unlikely: blur is 0.910 in the calibration cell)
- **B.** Only high-frequency-texture families (noise) are `no-premium`, consistent → *"the detector reads displacement plus high-frequency texture; the attack has no premium over benign noise of matched texture and displacement."* **(expected)** §6.1 becomes the main result.
- **C.** Inconsistent across layers or seeds → the claim is restricted to the layers/seeds where it holds, the variation is reported, and "every layer, five seeds" is dropped.

**`x`/`z` reading table (fixed a priori).** Branch strength order is A > B > C.

| `x` branch | `z` branch | Headline |
|---|---|---|
| B | B | **Strongest:** the claim holds regardless of representation. |
| B | ≠ B | Headline from `x`, consistent with the paper's "the SAE is not needed for the signal". The `z` discrepancy is reported as a finding: the SAE changes what the detector reads. |
| ≠ B | B | The claim holds only in SAE latent space. Weaker; the abstract must say "in SAE latent space". |
| same | same | The common branch holds for both representations. |
| any other combination | | Headline uses the **weaker** of the two branches. Both are reported. |

**Secondary (exploratory, report always).**
- **Alarm rate** per family at the threshold giving 5% FPR on held-out clean. Scores are near-binary, so this is the readable version of the AUC.
- Full score distributions.

**Steps.**
1. [ ] Step 0.
2. [ ] Generalize `collapse_driver.py` in place (guardrail 5) to take `--layer`, `--rep {x,z}`, `--seed`, `--band iqr|fixed`. Verify it reproduces the calibration cell **exactly** with `--layer mlp_10 --rep z --seed 42 --band fixed`.
3. [ ] Seeds 43–46: compute ‖Δx‖ at the 5 non-mlp_10 layers (missing today). This is outcome-blind, so it is allowed before the freeze.
4. [ ] *(after freeze)* Run all cells. Emit `outputs/p1_cells.csv`, one row per layer × seed × rep × family, with n_band, auc, ci_lo, ci_hi, verdict, alarm_rate. Also emit `metrics.json` with the sanity checks: label-vector alignment, calibration-cell reproduction, SAE health per layer and seed.
5. [ ] Report the branch.

**Plots (emit all to `outputs/`).**
- `p1_heatmap_{x,z}.png`: layer × family, cell = seed-mean AUC, annotated with the verdict, 0.60 contour. The whole gate in one figure.
- `p1_seeds.png`: for each family, the per-layer dots for the 5 seeds with CI bars and a 0.60 line. This is the consistency criterion.
- `p1_score_grid_{x,z}.png`: score histograms per family in the band, a layer grid (calibration-cell panel A for every layer). Candidate for the paper figure `fig_single_detector.pdf`.
- `p1_alarm.png`: alarm rate per family × layer.

---

## 4. P2 — Flip rate of matched benign controls (fixes W4)

**Freeze: [TO FREEZE]** (Friday 2026-10-09, with advisors)

**Type:** validity. It decides which families enter the analysis, so it must be fixed
**before** seeing P1 outcomes on the subset.

**Existing.**
- Stego ASR 0.00065 (`2026-06-29_h2-v2-eps0004/outputs/h2_crossval/asr_stego.json`), aggregate.
- Per-example flips exist only for FGSM (`2026-07-21_success-conditioned/driver.py`, `per_example_flips`). **Benign predictions were never saved.**
- Images: **deleted in the 2026-08-29 cleanup**. Regenerate from `2026-07-22_h2-matched-dx/outputs/calib/benign_*_dx.yaml` (see Step 0).
- **Pattern to follow for the join:** `2026-07-25_min-displacement-cw/make_examples.py` recomputes
  predictions and ‖Δx‖ with a forward pass from the images themselves instead of joining
  activation-derived CSVs (whose row order is permuted, see that experiment's
  `analyze.py:rec_index_of_activation_rows`). Do the same for the benign flips.

**Proposed fixed choices.**
- Flip is defined as perturbed prediction ≠ clean prediction, over clean-correct images (denominator 1536).
- A family is "benign in fact" if its flip rate is ≤ 10%.
- A family above 10% stays in the analysis, but the P1 analysis is **also** run on the prediction-preserving subset.
- "Robust" if |ΔAUC(full − subset)| ≤ 0.03 per cell.

**Branches.**
- **A.** All ≤ 10% and robust → one line in the §3.4 matrix.
- **B.** Some family is > 10% but robust → report it; the main analysis uses the subset.
- **C.** > 10% and not robust → that family becomes "label-changing benign" and the claim is recounted without it.

**Steps.**
- Forward pass of the benign images (GPU, minutes). Save per-example predictions, joined by label vector.
- Flip rate with a bootstrap CI by source.
- Later, the P1 subset re-run (CPU).
- Optionally, replace aggregate ASR with per-example ASR for stego, CW and PGD.

**Plots and tables.**
- `p2_flip.csv` and `p2_flip.png`: flip rate per family next to FGSM ASR, stego and CW.

---

## 5. P3 — Per-layer displacement matching (fixes W3)

**Freeze: [TO FREEZE]**

**Type:** validity of the matching. ‖Δx‖ distributions are outcome-blind: you may
plot them before the freeze.

**Existing.**
- `2026-07-22_h2-matched-dx/calibrate_dx.py` bisects on the **mean** at mlp_10 over 384 images (`DX_BOUNDS` ~l.47-52). Report: `outputs/calib/dx_calibration.json`.
- **Blur is at its search ceiling** (σ 7.9998 vs a bound of 8.0, kernel 11; ratio 0.893).
- The mismatch away from mlp_10 is large (means from `displacement.csv`):

| Layer | FGSM | Benign range |
|---|---|---|
| mlp_0 | 0.086 | 0.21–0.91 |
| mlp_3 | 0.97 | 1.07–2.47 |
| mlp_9 | 1.47 | 0.94–1.38 |
| mlp_11 | 1.08 | 0.91–1.05 |

**Proposed fixed choices.**
- **Post-hoc first (CPU).** Per layer, quantile-match (subsample) each family's ‖Δx‖ to FGSM's.
- **Match quality:** |SMD| ≤ 0.1 with n ≥ 100 per family after matching. Also report KS.
- **Split-half check:** calibrate the matching on half of the sources and verify on the other half.
- **"Sustained"** means the P1 verdict is unchanged on matched samples in the layers with acceptable matching.
- GPU per-layer recalibration only if the post-hoc match leaves n < 100 in a layer. Blur then needs a wider kernel.

**Branches.**
- **A.** Matching OK and P1 holds → "equal displacement at every layer" becomes true.
- **B.** n insufficient → recalibrate, or restrict the claim to the matched layers.
- **C.** Matching OK but the verdict changes by layer → the claim becomes layer-dependent.

**Plots.**
- `p3_dx_hist.png`: family × layer histograms, before and after matching.
- `p3_match.csv`: SMD, KS and n, before and after.

---

## 6. P4 — Below-ceiling regime, ε = 0.002 (fixes W2)

**Freeze: [TO FREEZE]** — the anchor choice is pending (PGD shortcut vs FGSM).

**Type:** confirmatory. This is the point with the most temptation to tune ε. Fix
everything before running.

**Existing.**
- FGSM 0.002 runs exist, but only with **input-L2** matched benign families:
	- `2026-06-23_corrected-rerun/outputs/h1_sweep/0002`: AUC 0.785
	- `2026-07-21_success-conditioned`
	- `2026-07-02_gap-robustness`: 5 seeds, mlp_0/6/10, no JPEG
- **No FGSM ε=0.002 ‖Δx‖ has been measured.**
- PGD ε=0.002: `2026-07-02_pgd-h2-eps0002`, AUC(z) 0.827, ASR 0.922.
- **Shortcut:** `2026-07-21_pgd-displacement/outputs/pgd_displacement_summary.csv` gives PGD-0.002 ‖Δx‖ at mlp_10 = 2.007, close to the E1 target of 1.994. The E1 dx-matched benign families may already match PGD-0.002. **Unverified per layer.**

**Proposed fixed choices.**
- **Metric:** ΔAUC = AUC(attack) − AUC(best matched benign), with a 95% CI by source bootstrap, in `x` and `z`, at mlp_10. Other layers only if P3 allows.
- **"No premium"** if the CI includes 0 or ΔAUC ≤ 0.03.
- **"Premium"** if ΔAUC > 0.03 and the CI excludes 0.

**Branches.**
- **A.** No premium below the ceiling → the power objection falls.
- **B.** Premium → *"at saturation the detector reads displacement; below it, a measurable adversarial-specific component of size Δ remains."*

**Steps.**
- (Outcome-blind) Verify per layer whether PGD-0.002 ‖Δx‖ matches the E1 families.
- Measure the FGSM-0.002 ‖Δx‖ target from the `h1_sweep/0002` images.
- *(After the freeze, with the anchor chosen)* Run the matched control. For FGSM: `calibrate_dx.py` + `run_pipeline.sh` with `fgsm_eps_0002.yaml`, GPU ≈ 1h, 32G.

**Plots and tables.**
- A ΔAUC table at ε 0.002 vs 0.004.
- An updated gap-regimes figure (`fig_gap_regimes.pdf` in the paper repo, `appendix.tex:152`).

---

## 7. P5 — Native resolution (E15)

**Freeze: [TO FREEZE]**

**Type:** scope decision, not a gate.

- **Proposed rule:** run only if P1–P4 are closed **and** ≥ 3 weeks remain before the submission date. Otherwise it stays a declared limitation (`main.tex:982-983`).
- The design already exists: `EXPERIMENT_PLAN_ATTACKS.md:218-241` (E15), with the pre-stated expectation "the pattern reproduces, or the scope shrinks".
- Standardized corruption severities are not implemented anywhere. The proposal is the ImageNet-C levels 1–5, pending Breno.
- **Do not start E15 without an explicit go in this file.**

---

## 8. P6 — §7 open question: benign family matched to the floor's input L∞

**Freeze: [TO FREEZE]**

**Type:** confirmatory, between two rival explanations.

**Existing.**
- `2026-07-25_min-displacement-cw`:
	- `outputs/full/floor_summary.json`: median ‖Δx‖ 0.298, median L∞ 0.1369, L2 8.39
	- `outputs/full/detection_auc.json`: AUC 0.999 in `x`, 0.990 in `z`
	- `outputs/full/min_displacement_floor.csv`: per-image `input_linf_pixel`
- Comparison anchor: JPEG with ‖Δx‖ 0.284, AUC(z) 0.604 (`2026-07-23_jpeg-matched-l2-dx/outputs/displacement_summary.json`).
- **Qualitative figure of the open question** (commit `e352ac3`, 2026-07-28): `2026-07-25_min-displacement-cw/make_examples.py`
  → `outputs/full/figures/attack_examples.png` (PCAD only, png is gitignored) + `examples_metrics.csv`.
  It shows CW-L2 (E7) next to the min-displacement attack on the same 5 sources (min/Q1/median/Q3/max).
  The min-displacement input is visible (L∞ px 0.12–0.18, vs 0.017–0.029 for CW-L2),
  while its ‖Δx‖ at mlp_10 is small (0.08–0.69, vs 0.25–5.78). A benign row with the same
  L∞ is the natural addition to this figure once P6 runs.
- The mlp_11 SAE fails the dead-feature gate (0.366). **Use `x` at mlp_10.**
- `main.tex:865-869` (paper repo) records that Breno decided on 2026-07-28 not to run this for AAAI. That decision is reopened for the journal.

**Proposed fixed choices.**
- **Family:** uniform or truncated-Gaussian noise with per-image L∞ target = the floor's `input_linf_pixel`.
- **"Input-driven"** if ‖Δx‖ is within ±20% of the floor and AUC ≥ 0.95.
- **"Adversarial structure beyond displacement"** if ‖Δx‖ is comparable and AUC ≤ 0.80.
- Otherwise, inconclusive.

**Branches.**
- **A.** Input-driven → the §7 flank closes in favor of the thesis.
- **B.** Structure beyond displacement → a bounded exception.
- **C.** Cannot match (e.g., the flip rate explodes, see P2) → the question stays open, and the attempt is reported.

**Plots.** One new row in the §7 table (CW floor · JPEG · L∞-matched benign) and an ‖Δx‖ vs AUC scatter.

---

## 8b. P7 — Stronger attack: APGD-CE at ε = 0.004

**Freeze: [FROZEN 2026-10-19 by Breno]** — approved in session 2026-10-19 (attack, ε,
two arms, blur option A with fallback C, E1 gate rule); written and committed by the
agent at Breno's request. Branch *wording* (below) is the agent's draft; Breno confirms
the sentences. The gate itself is frozen.

**Type:** confirmatory. Role (a): does the conclusion survive a stronger attack?

**Existing.**
- `2026-10-19_apgd-p7` pilot (outcome-blind), `outputs/pilot/seed42/pilot_metrics.json`:
  ASR 1.000, L∞ ok, input L2 6.027 (ratio 0.879 vs FGSM 6.853), ‖Δx‖ @ mlp_10 2.738
  (ratio 1.373 vs E1 1.994). Same sources as E1 seed 42 (bit-exact clean norms).

**Fixed choices.**
- **Attack:** APGD-CE, L∞, untargeted, ε = 0.004, 100 iterations, 1 restart
  (`attacks/apgd.py`; output = max-CE iterate, never the clean image).
- **Seeds:** 42–46 (`seed = 42 + k`); clean-only SAEs of the E1 multiseed run reused.
- **Arm L2 ("same budget"):** H2-v2 matched-L2 benigns (`benign_*_l2_0004.yaml`),
  reused by the pilot's pre-written rule (ratio within ±20%).
- **Arm Δx ("equal displacement"):** benigns recalibrated to APGD's mean ‖Δx‖ @ mlp_10
  (seed 42, 384 calibration images). Blur kernel 21, σ ≤ 16 (widened a priori). Any
  family outside ±20% of the target is `unmatched` in this arm: reported, excluded
  from the max-benign. Calibration: `outputs/calib/dx_calibration.json`.
- **Per-seed tolerance:** realized mean per family within ±20% of its arm's target
  (`matched_l2_ok` / `matched_dx_ok`); out of tolerance in a seed → recalibrate only
  that family in that seed and document it (E1 multiseed convention).
- **Evaluation:** `CLAUDE.md` §4 (grouped 5-fold by source, per family, n = 3200/task).
- **Cells (gated):** 2 arms × {x, z} at mlp_10. Other layers exploratory.
- **Metric:** gap_s = AUC(clean vs APGD) − max_f AUC(clean vs benign_f), per seed.
- **Gate (E1 multiseed rule, std = population over 5 seeds):**
  **no-premium** if mean + 2·std < 0.05; **premium** if mean − 2·std > 0.05; else
  **ambiguous**. Per cell.
- **Reported, not gated:** the original H2 gate (gap > 0.3 ∧ max benign < 0.7);
  absolute AUCs next to every gap (ceiling visibility); classifier accuracy on each
  benign family; per-example flip rate of APGD.

**Branches** *(wording: agent draft, Breno confirms)*.
- **A.** no-premium in all 4 cells → *"a stronger attack (APGD-CE, ASR 1.0) has no
  detection premium over benign perturbations matched in either input L2 or
  activation displacement."*
- **B.** premium in arm L2, no-premium in arm Δx → *"at equal input budget the stronger
  attack is more detectable, and the premium disappears at equal displacement."*
- **C.** premium in arm Δx (x or z) → *"a stronger attack carries a detectable component
  beyond displacement, of size gap."* Bounded exception; reported per cell.
- **D.** any other pattern (ambiguous cells, x ≠ z) → reported per cell, the claim is
  restricted to the cells where it holds.

**Steps.**
- [x] Pilot, seed 42 (outcome-blind).
- [x] Arm-Δx calibration (outcome-blind), job 832408: target 2.697; 4/4 within ±20% (blur σ 6.03, kernel 21); no `unmatched` family.
- [ ] 5-seed run (GPU estimate ~3–4 GPU-h; re-checked from calibration timings).
- [ ] Gate per cell + aggregation; `outputs/p7_cells.csv`, `metrics.json` with §5 sanity.

---

## 8c. P8 — Adaptive attack against the probe: APGD with a detector term

**Freeze: [FROZEN 2026-10-27 by Breno]** — choices 1–4 decided by Breno in session
2026-10-27 (new gate with A5.4 values; τ at 5% clean FPR; ε = 0.004 with sequential
escalation; attack the clean-vs-APGD-CE probe, x and z). Objective, cost estimate and
branch wording proposed by the agent and approved by Breno in the same session; written
by the agent at Breno's request. Frozen before any P8 code or run.

**Amendment (pre-results, Breno 2026-10-27).** Fixes a contradiction with §1 rule 3
(the failure rule depended on single-seed exploratory runs) and defines what the frozen
text left open. Written before any P8 run.
- **(i) Escalation and gate (option 1c).** ε = 0.004 and **ε = 0.032 are confirmatory
  (seeds 42–46)**; ε ∈ {0.008, 0.016} stay exploratory (seed 42, reported as a curve).
  Rationale: a larger budget only helps the attacker, so "fails with ε ≤ 0.032" needs
  confirmatory power at the strongest attacker, 0.032.
  - Escalation is decided **per cell**: every cell that does not reach evasion at 0.004
    (failure or grey zone) escalates.
  - Verdict per cell (mean over 5 seeds): **evasion** if ASR_adapt ≥ 0.5 at 0.004, or at
    0.032 → branch A/A′, and the sentence states the ε ("evades at ε = 0.032, not at
    0.004" when it evades only at 0.032); **failure** if ASR_adapt < 0.2 at 0.004 **and**
    at 0.032 → branch B; else **grey zone** → branch C.
- **(ii) Union over λ, run sequentially.** λ = 0.1 on every image, then λ = 1 on the
  images not yet successful, then λ = 10 on the rest. ASR_adapt is identical to the
  union. **Diagnostic set:** per image, the succeeding iterate of the smallest successful
  λ; images that fail every λ contribute their λ = 10 iterate. Also reported: ASR per λ
  stage, and ‖Δx‖ and cos θ **stratified by the successful λ** (to expose a possible bias:
  small λ keeps more CE pressure and so larger ‖Δx‖).
- **(iii) cos θ** = cos(Δf, w/σ) with w/σ = ∂s/∂f (s = w·((f − μ)/σ) + b), f = x (cell x)
  or z (cell z); Δz = z(x′) − z(x), not enc(Δx). The same quantity is computed for the
  P7 APGD-CE set as the baseline of the "adaptive vs APGD-CE" comparison.
- **(iv) Probe data.** Fold probes are trained from
  `2026-10-19_apgd-p7/outputs/runs/seed*/arm_L2/reps_mlp_10.pt` (clean, apgd) with
  `grouped_cv_auc(return_models=True)` — same grouping by source and same (deterministic)
  GroupKFold split as `CLAUDE.md` §4. Each image is attacked by the probe of the fold where
  it is held out. Sanity in the pilot: the fold AUCs equal the P7 `p7_auc.csv` values, and
  the torch probe reproduces the sklearn decision function (max |Δ| recorded).
- **(v) Square (gradient-free) check, reported, not gated:** on a few hundred images of
  every cell that ends in failure (branch B), to rule out gradient masking (Tramèr et al.
  2020); the paper's no-masking statement (main.tex:262) is otherwise an argument, not a test.
- **(vi) Retrained-probe threshold (Breno 2026-10-28, before (ii) ran).** Per cell, mean
  over the 5 seeds of the retrained probe's grouped-CV AUC (clean vs adaptive, clean-correct
  images): **A′ if ≤ 0.6, A if > 0.6** — A5.4's indetectability bar, so no new number.
- Cost: 11 GPU-h at ε = 0.004 confirmed by Breno (2026-10-27); ε = 0.032 (5 seeds), if
  triggered, ≈ 11 GPU-h more; 0.008/0.016 exploratory ≈ 4 GPU-h — confirmation at submit.

**Type:** confirmatory. Role: answers the objection "an attacker who knows the probe
evades it" (paper §3, Objection 4, second half). The first half (attack adaptive to the
displacement hypothesis) is the exploratory `2026-07-25_min-displacement-cw`.

**Why not A5.4.** A5.4-a/b (frozen 2026-07-02, never evaluated; the min-displacement run
states "no frozen gate is defined, relaxed or re-evaluated here") defines evasion as
displacement ≤ p95 clean ∧ best zoo AUC ≤ 0.6, i.e. an attack adaptive to the
hypothesis, not to the probe. Redefining its "ASR" would edit a frozen gate. P8 is a new
gate that **inherits A5.4's numbers** (0.5 / 0.2 / grey zone / ε ceiling 0.032) and
introduces no new threshold. A5.4 stays frozen and unused.

**Existing.**
- P7 (`2026-10-19_apgd-p7`): APGD-CE at ε = 0.004, ASR 1.000, AUC(clean vs APGD-CE) at
  mlp_10 = 0.999 (x) / 0.996 (z), ‖Δx‖ @ mlp_10 = 2.70. Clean-only SAEs of the E1
  multiseed run, seeds 42–46.
- `attacks/apgd.py` (`apgd_ce_attack`): loss is hard-coded CE; output = max-CE iterate.
  P8 needs a loss argument and a success-based output rule (below).

**Fixed choices.**
- **Threat model:** white-box on classifier and probe (ViT-B/16 up to mlp_10, mean pool,
  standardization, logistic weights). L∞, untargeted.
- **Probe attacked:** clean-vs-APGD-CE logistic probe at mlp_10, one per representation:
  x (primary cell) and z (secondary cell; ReLU SAE, piecewise differentiable). Grouped
  5-fold by source (`CLAUDE.md` §4): each image is attacked against the probe of the fold
  where it is held out. Probe weights frozen during the attack.
- **τ:** per fold, the 95th percentile of the probe score on that fold's held-out clean
  images (clean FPR = 5%). Also reported, not gated: detection rate at 1% FPR and the
  curve of detection vs τ.
- **Success per image:** wrong label ∧ s(x′) < τ.
- **Objective:** L(x′) = CE(f(x′), y) − λ · logit_probe(x′), λ ∈ {0.1, 1, 10};
  per image, success if any λ succeeds (union over λ, attacker-favourable). APGD
  schedule unchanged (100 iter, 1 restart). Output per image and λ: the last iterate
  that satisfies both conditions; if none, the max-L iterate.
- **ε:** 0.004 confirmatory, seeds 42–46. **Sequential rule:** only if no cell reaches
  evasion at 0.004, run ε ∈ {0.008, 0.016, 0.032}, seed 42, exploratory.
- **Metric:** adaptive success rate (ASR_adapt) over the clean-correct images, per seed.
- **Gate (per cell, mean over 5 seeds):** **evasion** if ASR_adapt ≥ 0.5; **failure** if
  ASR_adapt < 0.2 at every ε run; else **grey zone** → report the curve ASR_adapt × ε × λ.
- **Diagnostic (reported, not gated; expectation written before the run):**
  (i) ‖Δx‖ @ mlp_10 and cos θ between Δx and the probe direction w̃, adaptive vs APGD-CE;
  (ii) AUC of a probe **retrained** on clean vs adaptive (same protocol);
  (iii) transfer: score of the P1 single detector (clean vs FGSM) on the adaptive set.
  *Expectation (displacement reading):* ‖Δx‖ stays at attack scale (≫ 0.6, the largest
  regime-1 benign), evasion comes from cos θ, and the retrained probe detects the
  adaptive set at high AUC.
- **Sanity:** L∞ ≤ ε, clean/label alignment, SAE health at mlp_10 (z cell invalid-SAE
  otherwise), ≥ 300 held-out clean images per fold (τ set by ≥ 15 images).

**Branches** *(wording approved by Breno 2026-10-27)*.
- **A.** Evasion, retrained AUC high → *"an attacker who knows the probe evades it by
  rotating the displacement, not by removing it; a probe retrained on the adaptive
  examples detects them again."*
- **A′.** Evasion, retrained AUC low → *"the adaptive attack evades this probe and its
  retrained version"*; report ‖Δx‖ and read it against Objection 4 (open question).
- **B.** Failure → *"with ε ≤ 0.032, an attacker who knows the probe does not evade it."*
- **C.** Grey zone or x ≠ z → reported per cell; the curve is the result.

**Cost estimate:** P7 generate ≈ 1321 s / seed; 3 λ × 2 cells × 5 seeds
≈ 11 GPU-h at ε = 0.004; escalation, if triggered, ≈ 3 × 2 × 3 × 1321 s ≈ 7 GPU-h.

**Steps.**
- [x] Freeze (Breno, 2026-10-27).
- [x] Loss argument + success-based output in `attacks/apgd.py`; tests (detector term
      zero ⇒ identical to `apgd_ce_attack`). Done 2026-10-27: `apgd_attack(objective=...)`,
      `attacks/adaptive.py` (`ProbeObjective`), `hooks.py` `detach=False` opt-in;
      `tests/test_apgd_adaptive.py` (9) + `test_apgd.py` (7) pass; APGD-CE bit-exact vs P7 SHA 5418fc2.
- [x] Pilot, seed 42, 50 batches: sanity only (L∞, τ per fold, timings).
- [x] 5-seed run; gate per cell (2026-10-28: evasion in both cells at 0.004, no escalation).
- [x] Diagnostic (‖Δx‖, cos θ vs P7 baseline, retrained probe → A vs A′, transfer to P1) — 2026-10-28, branch A in both cells.

---

## 9. Order, reporting, log

**Order.** Step 0 → P1 (implementation + outcome-blind work now; confirmatory after
the freeze) ∥ P2 forward pass → P3 → P4 → P6 → P5.

**Reporting format** (end of every session, in addition to `CLAUDE.md` §8). Append to
the Log below:

```
### YYYY-MM-DD — <point> — <what ran>
- Jobs: <ids> · SHA: <sha> · Exp dir: experiments/<slug>/
- Numbers (from <path/metrics.json>): ...
- Gate verdict: branch A/B/C | not reached (why)
- Sanity: label alignment ok?, calibration-cell reproduced?, SAE health?
- Exploratory (not gated): ...
- Pending for Breno: ...
```

## Log

### 2026-10-07 — P1 — calibration cell (local, CPU)
- Exp dir: `experiments/2026-10-07_p1-calibration-cell/`
- Numbers (from its `outputs/metrics.json`):
	- noise 0.511 [0.464, 0.559]
	- dropout 0.774 [0.735, 0.812]
	- jpeg 0.861 [0.826, 0.892]
	- blur 0.910 [0.879, 0.936]
	- null 95th percentile ≈ 0.54
	- FGSM n in band 230
- Gate verdict: not applicable (calibration cell, excluded).
- Effect on the gate: CI three-band rule and alarm-rate secondary added to P1.
- Pending for Breno: freeze P1 (approve the `x`/`z` reading table); freeze P2–P6 after the advisors' meeting (2026-10-09).

### 2026-10-07 — Step 0 + P1 steps 2–3 (outcome-blind; PCAD)
- Jobs: 829398 (calib poti3), 829399/829400 (regen smokes), 829402 (seed 42 regen, poti3) · queued: 829397 (calib tupi1), 829403 (seeds 44, 46, tupi) · SHA: 363860a (driver), 0455df7 (regen) · Exp dir: `experiments/2026-10-07_p1-single-detector/`
- Numbers (from `outputs/step0_equivalence.json`, `outputs/step0_regen42_vs_e1.json`, `outputs/calib_repro_*/metrics.json`, `outputs/band_diag/*/band_diagnostics.json`):
	- Playground vs E1 seed 42: labels equal; ‖Δx‖ blur/jpeg ≤ 9.5e-7, FGSM ≤ 9.7e-3; **noise/dropout differ** (max 3.56 / 3.52 @ mlp_10). Cause: CUDA RNG depends on GPU model.
	- Seed 42 regenerated on poti (RTX 4070 = E1's GPU): 4 benigns bit-exact (‖Δx‖ and z, 6 layers); FGSM ‖Δx‖ ≤ 1.95e-3.
	- Calibration cell via the generalized driver: stats path bit-exact on the published scores; full re-fit on poti3 AUCs 0.5114 / 0.9096 / 0.8611 / 0.7737 vs published 0.5115 / 0.9096 / 0.8611 / 0.7735 (not bit-exact; LBFGS on a separable fold is CPU/BLAS-sensitive). tupi1 (original node) pending.
	- n in FGSM-IQR band, seed 42: mlp_0 benigns 0/63/1/1; mlp_3 3/1137/56/23 (noise/blur/jpeg/dropout); mlp_6–11 all ≥ 161.
- Gate verdict: not reached (P1 was `[TO FREEZE]` during this work; no non-calibration cell scored — driver refused). P1 was frozen afterwards upstream (3460b34).
- Sanity: label alignment ok (all families, 6 layers); calibration cell reproduced to 3 d.p., not bit-exact (pending tupi1); SAE health seed 42 only mlp_10 passes.
- Exploratory (not gated): none.
- Pending for Breno: seeds 43/45 need cidia (reserved to 2026-10-12) or OK for fresh draws; open for the frozen P1 design — insufficient n at mlp_0/mlp_3 under the IQR band, z SAE health, and whether to pin the node class for confirmatory runs. See `CLUSTER_NOTES.md` 2026-10-07 (sessão PCAD).

### 2026-10-07 — P1 — confirmatory cells, seeds 42/44/46 (partial; poti3)
- Jobs: 829403 (seeds 44/46 regen, tupi2) · 829461 (cells + aggregation, poti3) · SHA: 42855e5 · Exp dir: `experiments/2026-10-07_p1-single-detector/`
- Numbers (from `outputs/confirm/p1_cells.csv`, `p1_layer_agg.csv`, `p1_gate.json`):
	- Seed-aggregated x (3 seeds): noise no-premium at mlp_6/9/10/11 (AUC 0.378 / 0.261 / 0.296 / 0.296); blur, jpeg, dropout premium at mlp_6/9/10/11; mlp_0 insufficient (all families), mlp_3 insufficient except blur (premium, 1.000).
	- z @ mlp_10 (3 seeds): noise 0.490 [0.46, 0.52] no-premium; blur 0.903, jpeg 0.846, dropout 0.744 premium. z at other layers: invalid-SAE or insufficient (not gated).
- Gate verdict: not reached — seeds 43/45 missing (x: 12 gated cells; z: 2).
- Sanity: label alignment and fold replication ok in 36/36 cells; calibration stats path bit-exact; poti3 re-fit identical to the earlier poti3 re-fit; seeds 44/46 regen bit-exact vs archive at mlp_10.
- Exploratory (not gated): alarm rates and collapse test in each `cells/*/metrics.json`.
- Pending for Breno: seeds 43/45 on cidia (from 2026-10-13). Note: the x noise AUCs are below 0.5; the frozen rule labels any CI upper ≤ 0.60 "no-premium" — flagged, not read.


### 2026-10-20 — P7 — confirmatory cells, seeds 42–46 (gate layer complete)
- Jobs: 832420 (GPU stage, 5 seeds, RTX 4070, 2.58 GPU-h) · 832541 (detect, poti3; exploratory layers continue in a resume job) · SHA: 5418fc2 · Exp dir: `experiments/2026-10-19_apgd-p7/`
- Numbers (from `outputs/metrics.json`, `outputs/p7_cells.csv`; gap = AUC(APGD) − max matched benign, mlp_10, 5 seeds, pop. std):
	- L2 x: gap 0.077 ± 0.005 (mean+2sd 0.088, mean−2sd 0.066) → **premium**; APGD AUC 0.999, max benign 0.922 (blur in 5/5 seeds)
	- L2 z: gap 0.271 ± 0.010 (0.291 / 0.251) → **premium**; APGD 0.996, max benign 0.725 (blur 5/5)
	- Δx x: gap −0.001 ± 0.000 (0.000 / −0.001) → **no-premium**; APGD 0.999, max benign 1.000 (noise 5/5)
	- Δx z: gap −0.003 ± 0.001 (−0.000 / −0.005) → **no-premium**; APGD 0.996, max benign 0.999 (noise 5/5)
- Gate verdict: **branch B** (premium in both L2 cells, no-premium in both Δx cells). Original H2 gate (reported only): fails in 20/20 seed-cells.
- Sanity: clean alignment 9/9 runs and label alignment in both arms, all seeds; APGD L∞ ≤ ε, 0 unperturbed, ASR 1.0; per-seed tolerance ok (L2 ratios 1.12–1.15, Δx 0.96–1.05); mlp_10 SAE healthy 5/5.
- Flag (not read): in arm Δx the max-benign AUC is at ceiling (x 1.000, z ≥ 0.999), so the Δx gaps sit near 0 with AUCs saturated; absolute AUCs reported as pre-registered.
- Exploratory (not gated): other 5 layers still running.
- Pending for Breno: reading of branch B with advisors.
- (2026-10-20, addendum) Exploratory layers done (832541 timeout at 386/600 → resume 832575, 600/600; gate cells unchanged, branch B). x only (z invalid-SAE outside mlp_10): arm L2 gap −0.000/0.000/0.043/0.144/0.077 at mlp_0/3/6/9/11 (no-premium, no-premium, ambiguous, premium, premium); arm Δx no-premium at all 5 layers (gaps −0.002…0.000). AUCs at ceiling (1.000) at mlp_0/3 in both arms. Source: `experiments/2026-10-19_apgd-p7/outputs/metrics.json` (`exploratory_cells`). Exploratory — not gated, not read.

### 2026-10-28 — P8 — gate at ε = 0.004, seeds 42–46
- Jobs: 833628 (pilot seed 42, reused) · 833631–833634 (seeds 43–46) · RTX 4070 · SHA: 8ac02a6 · ~7.7 GPU-h · Exp dir: `experiments/2026-10-27_p8-adaptive/`
- Numbers (from `outputs/metrics.json`; ASR_adapt over clean-correct images, mean ± pop. std over 5 seeds):
	- cell x: **0.774 ± 0.010** (0.772 / 0.788 / 0.769 / 0.759 / 0.781) → **evasion**
	- cell z: **0.730 ± 0.017** (0.734 / 0.705 / 0.716 / 0.737 / 0.756) → **evasion**
	- Share by successful λ: x 0.772 at λ = 0.1 (0.001 at 1, 0.000 at 10); z 0.713 at 0.1, 0.011 at 1, 0.006 at 10.
- Gate verdict: evasion in both cells at ε = 0.004 → per amendment (i), no escalation. Branch **A or A′** — decided by the retrained-probe diagnostic (ii), not yet run.
- Sanity: fold AUCs = P7 in all seeds; L∞ ≤ ε; clean features vs P7 reps ≤ 7.2e-7; torch vs float64 probe score ≤ 7.3e-6; `success` ≡ `lam_success > 0`; mlp_10 SAE healthy 5/5 (P7).
- Decided by Breno 2026-10-28, before any diagnostic: (a) diagnostics use clean-correct images only, same filter on the P7 APGD-CE baseline. Pending: (c) scope of the reuse rule for analysis/sanity-script fixes.

### 2026-10-28 — P8 — diagnostics; branch per cell
- Run: `p8_diag.py --retrained --retrained-threshold 0.6` (CPU, claude-dev session on draco2) · SHA of data: 8ac02a6 · clean-correct images only (decision (a)).
- Numbers (from `experiments/2026-10-27_p8-adaptive/outputs/diag/diag_metrics_with_retrained.json`; medians are seed-means of per-seed medians):
	- (ii) retrained probe AUC, mean over 5 seeds: **x 0.991** (0.990–0.991), **z 0.998** (0.998–0.998) → both > 0.6.
	- (i) ‖Δx‖ @ mlp_10, median: x adaptive 2.550 vs APGD-CE 2.375; z adaptive 2.823 vs 2.375. cos θ = cos(Δf, w/σ), median: x adaptive −0.032 vs APGD-CE +0.092; z −0.002 vs 0.000.
	- (i) by successful λ (pooled n over seeds): x λ=0.1 n=5939, ‖Δx‖ 2.357, cos −0.020; λ=1 n=8; λ=10 n=1; fail n=1741, ‖Δx‖ 3.323, cos −0.143. z λ=0.1 n=5482, ‖Δx‖ 2.784, cos −0.002; λ=1 n=83; λ=10 n=44; fail n=2080, ‖Δx‖ 2.871.
	- (iii) transfer to the P1 single detector (clean vs FGSM; seeds 42/44/46): x adaptive AUC 0.420 / 0.439 / 0.339, detection at P1 τ 0.157 / 0.127 / 0.091 (APGD-CE: AUC ≥ 0.996, det ≥ 0.982); z adaptive AUC 0.509 / 0.655 / 0.591, det 0.402 / 0.571 / 0.505 (APGD-CE: AUC ≥ 0.951, det ≥ 0.855).
- Gate verdict: **branch A in cell x and in cell z** (evasion at ε = 0.004 ∧ retrained AUC > 0.6, amendment (vi)).
- Sanity: as in the gate entry; P1 ↔ P8 source join by label ok, clean features P1 vs P8 ≤ 4.8e-7.
- Flag (not read): in cell z, cos θ is ≈ 0 for both the adaptive set and APGD-CE.
- Pending for Breno: reading of branch A (and of the pre-registered expectation: ‖Δx‖ at attack scale, evasion via cos θ, retrained probe detects) with advisors; P1 transfer for seeds 43/45 waits on their P1 reps (cidia).

### 2026-10-28 — P8 — exploratory: score-change decomposition (no gate)
- Run: `p8_score_decomp.py` (CPU) · clean-correct images, 5 seeds pooled (n = 7689 per cell) · `"exploratory": true`.
- Numbers (from `experiments/2026-10-27_p8-adaptive/outputs/diag/score_decomposition.json`; median [q25, q75]; Δs = ‖w/σ‖·‖Δf‖·cos θ):
	- cell x: ‖w/σ‖ 97.1 [94.6, 97.8]. Adaptive ‖Δf‖ 2.546 [1.841, 3.695], cos −0.032 [−0.082, −0.007], Δs −7.85 [−24.9, −1.72] (cos < 0 in 0.821). APGD-CE ‖Δf‖ 2.372 [1.792, 3.274], cos 0.092 [0.063, 0.126], Δs 21.3 [16.8, 26.2] (cos < 0 in 0.000).
	- cell z: ‖w/σ‖ 4.70e4 [4.07e4, 8.06e4]. Adaptive ‖Δz‖ 1.415 [1.004, 2.048], cos −0.0022 [−0.0069, −0.0006], Δs −173 [−575, −46] (cos < 0 in 0.995). APGD-CE ‖Δz‖ 1.279 [0.944, 1.745], cos 0.0003 [0.0002, 0.0005], Δs 22.0 [16.0, 29.4] (cos < 0 in 0.003).
	- w/σ concentration (median over the 25 fold probes): z top-10 dims carry 0.810 of ‖w/σ‖², their σ median 1.6e-5 vs 8.9e-4 over all dims, 104 dims with σ < 1e-4; x top-10 0.208, σ 0.040 vs 0.071, 0 dims < 1e-4.
- Sanity: factors reproduce per_example Δs (max |Δ| 1.3e-5 in x, 1.4e-3 in z on Δs of order 10²).
- Flag (not read): in z, w/σ is dominated by near-constant latents, so the scale of cos θ there is set by those dimensions and is not comparable to x.

# Research Status Report — *Magnitude, Not Meaning* (2026-07-21)

Layered document: **Part I** is a one-page executive summary (meeting-ready);
**Part II** is the technical body — evidence organized by claim, open threats,
and the E1–E13 roadmap with paths to every number. Every quantitative claim
cites its file on disk (CLAUDE.md guardrail 2). Nothing here relaxes a frozen
gate or decides narrative (guardrails 3–4); scope questions are flagged in §6.

---

## Part I — Executive summary

**Where the project stands.** The original hypotheses are dead and their
falsification is stable, multi-attack, and multi-scale: detection AUC scales
monotonically with ε for both FGSM and PGD (H1), and the adversarial-vs-benign
gap stays below the frozen 0.3 gate in every regime tested — saturated and
non-saturated, FGSM and PGD (H2). What survived is smaller but real: a
**robust residual specificity gap of ~0.15–0.23** that (i) passes the frozen
robustness gate G5.3, (ii) lives in the **SAE encoding** (gap_z ≈ 0.199 vs
gap_x ≈ 0.066 at ε=0.004), and (iii) is a **mid/late-layer** phenomenon
(negative at mlp_0). The paper's thesis — detectability is a function of
activation-space displacement ‖Δx‖, not of functional adversarialness — now
has an execution plan (E1–E13, `EXPERIMENT_PLAN_ATTACKS.md`) and a validated
tests-first library (units A–F, 17/17 green, job 806191).

**Headline numbers** (sources in Part II):

| Result | Value | Gate | Verdict |
|---|---|---|---|
| H1 FGSM, corrected protocol | AUC 0.67 → 1.00 over ε, saturates ≥0.012 | \|r\|<0.3 ∧ var<10⁻³ ∧ mean>0.95 | ❌ falsified |
| H1 PGD (pre-registered "most rigorous") | AUC 0.66 → 1.00, saturates ~ε=0.004 | same | ❌ falsified |
| H2 FGSM ε=0.012 | gap 0.0605 (fgsm 0.9999, ceiling) | gap>0.3 ∧ max_benign<0.7 | ❌ fails |
| H2 FGSM ε=0.004 (matched-L2 verified) | gap 0.1993 (fgsm 0.9319, blur 0.7326) | same | ❌ fails |
| H2 PGD ε=0.002 (matched-L2 verified) | gap 0.2244 (pgd 0.8273, blur 0.6029) | same | ❌ fails |
| G5.3 gap robustness (frozen 2026-07-02) | gap_z−2σ > 0.05 at ε∈{0.002,0.004}, mlp_6 & mlp_10 | frozen | ✅ **PASS** |
| Signal zoo best gap | S7 feature-frequency 0.233; z 0.199; raw x 0.066 | — | SAE-encoding effect |
| ‖Δx‖ amplification (new, smoke) | FGSM 2.00 vs benign 0.19–0.59 at matched input-L2 | — | E5 needs matched-‖Δx‖ |

**Decided:** Phase 5 frozen (gates G5.3, A5.4-a/b); E1–E13 tiering and the
activation-space displacement axis (Breno, 2026-07-21); E10/E11/E13 deferred
post-v2; stego reframed as control, not attack.

**Pending (human):** scope of 5.4 adaptive attack (workshop paper vs thesis
chapter) — blocks 5.4 execution; `git push` of 31 local commits; RESEARCH_LOG
registration of every run since 2026-06-29; main-text vs appendix reporting
choices at write-up time.

---

## Part II — Technical body

## 1. Experimental arc

| When | What | Turning point |
|---|---|---|
| 2026-04-20/21 | Phase 0: pipeline unblocked, linear probe (val_acc 0.9486) | Legitimate attacks possible at all |
| 2026-04-23 | **Clip bug found** (FGSM L2 ≈284 vs ~20 theory); Phases 1–3 v2 | Pre-fix "H1 confirmation" exposed as OOD artifact |
| 2026-04-24 | Phases 0–3 closed: H1, H2 falsified (0.80 fgsm / 0.62–0.68 benign) | "Mixture" reading born |
| 2026-05-28→06-01 | D3.b variants: multi-seed, layer sweep, MLP, ViT-L, TopK | Negative result is stable, not rescued by any variant |
| 2026-06-03 | D3.b gate closed with advisors: negative paper + characterize distribution | Narrative pivot |
| 2026-06-24 | **Protocol recalibration** (grouped-CV, per-family, honest layer) + adversarial critique | Old 0.65 was pooled/in-sample artifact; saturation problem exposed |
| 2026-06-29→07-02 | Non-saturated regime: H2-v2 @0.004, decomp, gap-robustness, PGD, zoo | Residual gap survives controls; **G5.3 PASS**; "SAE not load-bearing" reversed |
| 2026-07-21 | E1–E13 plan (rev. 2) + attack library A–F validated on-node | Execution phase begins |

## 2. State of the evidence, claim by claim

Status labels: **ESTABLISHED** (multi-run, gated, controlled), **SUPPORTED**
(single-run or single-cell, controls OK), **REVERSED** (earlier reading
overturned by better regime), **OPEN** (untested).

### C1 — Detection scales with magnitude; H1 is falsified. ESTABLISHED
- FGSM corrected protocol: AUC 0.6697 (ε=0.001) → 0.9319 (0.004) → 0.9999
  (0.012) → 1.0 (≥0.016).
  `experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/magnitude_sweep_metrics.csv`
- PGD (pre-registered as the most rigorous H1 test): 0.6625 → 0.8274 (0.002)
  → 0.9693 (0.004) → 1.0 (0.032); ASR 0.58→1.0.
  `experiments/2026-07-02_pgd-h1h2/outputs/h1_sweep/magnitude_sweep_metrics.csv`
- Historical April numbers (0.65–0.86) were deflated by pooled/in-sample
  protocol; the corrected curve is steeper and saturates. The pre-fix flat
  curve (~0.88) was the clip-bug artifact (RESEARCH_LOG 2026-04-23).

### C2 — Adversarial specificity stays below the frozen gate in every regime. ESTABLISHED
Three independent H2 evaluations, all `H2_pass=False`:
- ε=0.012 FGSM: gap 0.0605 — but measured against a ceiling (fgsm 0.9999), so
  low-information. `experiments/2026-06-23_corrected-rerun/outputs/h2_crossval/metrics.json`
- ε=0.004 FGSM, `matched_l2_ok=True`, `clean_alignment_ok=True`: fgsm
  0.9319±0.0047; matched benigns blur 0.7326, dropout 0.6172, jpeg 0.6038,
  noise 0.5742; **gap 0.1993**; ASR 0.762.
  `experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval/metrics.json`
- ε=0.002 PGD, matched (jpeg excluded, L2 floor): pgd 0.8273±0.0154; max
  benign blur 0.6029 (<0.7 ✓); **gap 0.2244**; ASR 0.922.
  `experiments/2026-07-02_pgd-h2-eps0002/outputs/h2_crossval/metrics.json`
- Non-matched controls (ctrl_* at L2≈20) reach 0.85–0.94 — displacement, not
  structure, dominates detectability. Same files.

### C3 — The residual gap is real: G5.3 passes. ESTABLISHED (frozen gate)
- gap_z − 2σ > 0.05 at both ε=0.002 (mlp_6 +0.079, mlp_10 +0.148) and ε=0.004
  (mlp_6 +0.117, mlp_10 +0.176), ≥5 seeds. mlp_0 fails (negative gap).
  `experiments/2026-07-02_gap-robustness/outputs/gap_robustness_summary.csv`
- **Anti-condition caveat (frozen):** at ε=0.004 the logit-scale comparison
  fires — gap_x is compatible with gap_z at mlp_6/10 (x is
  ceiling-compressed at 0.99). At ε=0.002, z is logit-distinct from x. The
  claim "SAE adds specificity" is defensible only in the deeper non-saturated
  regime (ε=0.002).

### C4 — The specificity lives in the SAE encoding, not in raw activations. REVERSED → SUPPORTED
- Saturated regime (ε=0.012) said "SAE not load-bearing": x = z ≈ 1.0 at all
  6 layers. `experiments/2026-06-22_sae-residual-decomp/outputs/decomposition_metrics.csv`
- Non-saturated (ε=0.004, mlp_10) reverses it: gap by representation —
  **z 0.199, x̂ 0.178, r 0.079, x 0.066**; scalar controls ≤0.05.
  `experiments/2026-06-30_decomp-eps0004/outputs/decomposition_metrics.csv`
- Signal zoo (ε=0.004, mlp_10, one protocol): best gap **S7 feature-frequency
  0.233**; z 0.199; dense x/r are generic (high AUC, low gap); reviewer
  baselines weak (S8 Mahalanobis gap 0.15, S6 cosine 0.07, S5 ‖r‖ 0.05);
  non-linearity adds ~nothing (N1/N2); max-pool > mean-pool on x.
  `experiments/2026-07-02_signal-zoo/outputs/zoo/zoo_metrics.csv`
- Caveat: single layer/cell for the zoo; C3's logit anti-condition bounds how
  far "SAE amplifies specificity" can be pushed at ε=0.004.

### C5 — The gap is a mid/late-layer effect, not low-level. SUPPORTED (nuances C1's critique)
- The 2026-06-24 critique read "mlp_0 = 1.0 ⇒ pixel-space signal" from the
  saturated table. In the non-saturated regime the *specific* component is
  **negative at mlp_0** (−0.261 @0.002, −0.046 @0.004) and positive at
  mlp_6/mlp_10 (C3 source). Displacement is detectable everywhere;
  *specificity* is not.

### C6 — No D3.b variant rescues H1∧H2 (scale, capacity, parametrization, seed, layer). ESTABLISHED
- Multi-seed (5): AUC 0.6494 ± 0.0170 — stable negative.
  `experiments/2026-05-28_fgsm-multiseed-mlp11/outputs/runs/eval_seed*/metrics.json`
- Layer sweep: only mlp_11 passes SAE health (others FVE<0.9); health-valid
  layer has the *lowest* AUC (0.5468).
  `experiments/2026-05-28_fgsm-layersweep/outputs/runs/eval_mlp*/metrics.json`
- MLP detector: +0.1377 over linear (0.6845 vs 0.5468) — capacity moves the
  number but not past any gate.
  `experiments/2026-05-28_mlp-detector-mlp11/outputs/runs/eval_mlp/metrics.json`
- ViT-L/16 (5 seeds): 0.4905 ± 0.0043 — scale makes it worse (−0.159 vs ViT-B).
  `experiments/2026-06-01_fgsm-vit-l-multiseed/outputs/runs/eval_seed*/metrics.json`
- SAE TopK: +0.0522, but fails dead-features gate (45.8% > 30%).
  `experiments/2026-06-01_sae-topk-mlp11/outputs/runs/eval_topk/metrics.json`
- Note: D3.b-era "mlp_11" numbers were actually mlp_10 (first-key bug, fixed
  2026-06-24); comparisons within the era remain internally consistent.

### C7 — Stego is a low-displacement control, not an attack. ESTABLISHED
- ASR ≈ 0.001 (vs FGSM 0.762, PGD 0.922); detection at chance (0.5189 /
  0.5170). Sources: the two H2 v2 `metrics.json` above. Paper must not call
  it an attack (design-matrix reframe, `EXPERIMENT_PLAN_ATTACKS.md` §0).

### C8 — The network amplifies adversarial input 3–10× in activation space. SUPPORTED (new, smoke-scale)
- At matched *input* L2, ‖Δx‖ at mlp_10: FGSM **2.00** vs benigns 0.19–0.59;
  collapse test on these scores: `family_adds_power=True` (p=0.0,
  ΔR²=0.282, n=6400) — expected, since the ‖Δx‖ supports barely overlap.
  `experiments/2026-07-21_attack-lib-smoke/outputs/smoke_results.json`,
  `.../displacement_fgsm.csv`
- Consequence: **input-L2 matching does not produce overlapping ‖Δx‖
  supports.** E5's overlap test is uninterpretable without benign families
  recalibrated toward FGSM's ‖Δx‖ range (or an amplification-aware analysis).
  This is the single most important design input for E1.
- Open question this raises (E7 branch c territory): if displacement itself
  is *caused* by adversarial structure, "magnitude, not meaning" needs the
  more careful statement — the detector reads displacement; the displacement's
  origin is structural.

## 3. Open threats to validity

| # | Threat | Where stated | Status |
|---|---|---|---|
| T1 | Ceiling/saturation makes comparisons vacuous at ε≥0.012 | CRITIQUE §3.4 | Mitigated by 0.002–0.004 runs; decomposition table still ε=0.012-only for Part A (E2 pending) |
| T2 | Fold-std understates variance (shared seed/SAE/attack draw) | E4 rationale | Open — no multi-seed on headline v2 numbers; no gap CI; no null controls run |
| T3 | AUC(ε) curve compatible with "structure scales with ε" | E3 rationale | Open — no success-conditioned AUC yet |
| T4 | No successful low-displacement adversarial anchor (stego doesn't flip labels) | Design matrix §0 | Open — E7 (CW/DeepFool) is the candidate; torchattacks in requirements |
| T5 | Stego chance-level AUC may be a mean-pooling artifact | E9 rationale | Open — token-resolved probe not run (activations on disk) |
| T6 | Mechanism untested: which part of Δx carries the score | E12 rationale | Open — E12a is near-free (J = W at head input) |
| T7 | Construct drift: "model knows" was never operationalized | CRITIQUE §3.3 | Narrative-level; belongs to the paper reframe (Breno/advisors) |
| T8 | ‖Δx‖ support overlap across families (new) | C8 above | **Blocks E5 as designed** — calibration decision needed in E1 |
| T9 | Sonda linear+mean-pool cannot certify *absence* of fine signal | CRITIQUE §3.5 | Partially addressed (zoo N1/N2: non-linearity ~no gain; N3 max-pool); full E13 deferred to thesis |

## 4. Roadmap — E1–E13 mapped to what each one closes

Infra status: attack library units A–F validated end-to-end on a compute node
(17/17 tests, job 806191); `compute_displacement` and `emit_scores` CLIs work
on real activations; `evaluation.py`/`signals.py` frozen at 0 diff.

| Exp | Closes | Already covered? | Depends on | Cost | Can it flip the thesis? |
|---|---|---|---|---|---|
| **E1** H2 @0.004 + ‖Δx‖ emission | T1, T8, R-C1 | **Largely anticipated** by `2026-06-29_h2-v2-eps0004` (gate + matched-L2 done). New: per-example ‖Δx‖ per layer, support-overlap check, likely benign recalibration toward matched-‖Δx‖ (C8) | — | moderate | Yes — if the gap *widens* well past 0.06/0.199, specificity returns |
| **E2** decomp @0.004, 6 layers | T1 (for L2/L3 claims) | Partially — mlp_10 only (`2026-06-30_decomp-eps0004`); other 5 layers pending | — | low | Yes — z > x at sub-saturation across layers falls "SAE not load-bearing" (already reversed at mlp_10; E2 decides generality) |
| **E3** ASR + success-conditioned AUC | T3 | ASR per ε already in H1 CSVs; conditioning not done | existing runs | ~zero | Yes — success ≠ unsuccessful AUC at same ε breaks magnitude reading |
| **E4** stats package (seeds, bootstrap, gap CI, nulls) | T2 | Nothing on v2 numbers (D3.b multi-seed was old protocol) | alongside E1/E2 | (b),(c) ~zero; (a) moderate | Guards, not flips |
| **E5** score–‖Δx‖ collapse figure | The title claim | Smoke ran the machinery; result uninterpretable until T8 fixed | E1 | low after E1 | Yes — family adds power at overlapping supports ⇒ structure visible |
| **E6** PGD sweep + ‖Δx‖ | pre-registered debt | H1 sweep + H2 done (`2026-07-02_pgd-*`); ‖Δx‖ per ε and E5-curve placement pending | E1 infra | low | PGD off the FGSM curve at matched ‖Δx‖ would show structure priced in |
| **E7** CW/DeepFool | T4 — the empty cell | Not run; torchattacks-3.5.1 in requirements | E5 infra | moderate | **The sharpest test**: small ‖Δx‖ + AUC≥0.8 falsifies; small ‖Δx‖ + AUC≤0.6 is the strongest support |
| **E8** Mahalanobis baseline | reviewer anchor | **Partially done**: S8 in zoo @0.004/mlp_10 (fgsm 0.7095, gap 0.15). Full: all layers/tasks | — | low | Supports generic-displacement reading if it reproduces probe numbers |
| **E9** token-resolved stego probe | T5 | Not run; activations on disk | — | low | Rescopes L4 if stego becomes detectable un-pooled |
| **E12a/b** j-space decomposition | T6 | Not run; W on disk (E12a) | E12b needs per-example Jacobians | low / low-mod | Yes — AUC(Δx∥) high means detector reads the functional direction |
| E10/E11/E13 | transfer / patch / full non-linear | deferred post-v2 (decision 2026-07-21) | — | — | — |
| Phase 5.4 adaptive attack | Degree-3 clincher | **Blocked on scope decision** (workshop vs thesis) | zoo (done), decision | high | Both frozen outcomes (A5.4-a/b) publishable |

**Suggested execution reading** (consistent with the plan's own ordering, plus
what the inventory shows is already done): the zero-cost batch first — E3,
E4(b,c), E9, E12a — then E1 with the matched-‖Δx‖ calibration decision built
in (this is the one design question C8 forces), E2's remaining five layers and
E4(a) alongside, then E5, with E6's ‖Δx‖ placement and E8's full version in
parallel, and E7 once the E5 curve exists.

## 5. Known bookkeeping debt (state ≠ records)

- Status mismatches — outputs exist but README/meta say otherwise:
  `2026-06-22_sae-residual-decomp` (meta "planned", CSV present),
  `2026-06-23_corrected-rerun` (README "scaffold, NÃO submetido"; job 797211
  ran), `2026-07-02_pgd-h1h2`, `2026-07-02_pgd-h2-eps0002`,
  `2026-07-02_signal-zoo` (README checkboxes empty; meta/outputs done).
- RESEARCH_LOG.md has no entries after 2026-06-24: the H2-v2 runs,
  decomp @0.004, gap-robustness/G5.3 verdict, PGD pair, zoo consolidation and
  the attack-library build are all unregistered.
- `MEETING_SUMMARY_2026-06-24.md` and this report are untracked.

## 6. Decisions & pendencies

**Breno / advisors (scope & narrative — guardrail 4):**
1. Phase 5.4 adaptive attack: workshop paper vs thesis chapter. Blocks 5.4.
2. Paper reframe wording (T7): how far to go on retiring "introspection via
   SAEs" given C4/C5 partially rehabilitate the SAE at non-saturated ε.
3. E1 calibration decision (from C8): keep input-L2 matching + overlap check,
   or move to matched-‖Δx‖ benigns. The plan (rev. 2, C-2 note) anticipates
   this; the smoke data now says the overlap check will fail as-is.
4. Reporting scope (main text vs appendix) at write-up time.

**Operational (from CLUSTER_NOTES.md, still open):**
- `git push`: 31 local commits ahead of origin/main (01f7b04..HEAD) — Breno.
- Register everything since 2026-06-29 in RESEARCH_LOG.md (see §5).
- Fix the five README/meta status mismatches (§5).
- Next compute step per 2026-07-21 notes: sbatch keystone smoke
  (compute_displacement + emit_scores on mlp_10 → collapse_test → E5 overlap
  figure), then scaffolds for E1/E2/E5/E6/E7/E8/E9/E12.

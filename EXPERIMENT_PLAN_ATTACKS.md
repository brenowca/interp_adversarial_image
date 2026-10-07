# Attack & Experiment Plan — "Magnitude, Not Meaning"

**Status:** revised after Breno's review of the first draft (C-1..C-3, I-1..I-3,
E12 promotion). Drafted 2026-07-21, revised same day.
**Changelog (rev. 2):** displacement axis fixed to **activation space** everywhere
(C-1); E5 reframed as an **overlap/collapse test** on per-example scores (C-2);
E1 made explicitly **additive** to the frozen gate (C-3); E4 expanded into a
statistical-rigor package with multi-seed/bootstrap, gap CIs, and null controls
(I-1, I-2); E3 power caveat added (I-3); **E12 promoted to paper scope (Tier 2)**
with a concrete Jacobian definition; E10/E11 confirmed deferred post-v2.

**Mapping to the review's top-3 TODOs:**
1. *Decomposition at sub-saturated ε + honest variance* → **E2 + E4**
2. *Direct test: detector score vs measured activation displacement, success-conditioned* → **E5 + E3** (infra from **E1**)
3. *Minimal-norm attack replacing stego as the low-displacement adversarial anchor + success rates everywhere* → **E7 + E3** (with **E9** defending what remains of the stego result)

**Rule inherited from CLAUDE.md:** frozen H1/H2 gates are untouched — see C-3 note
in E1. Every experiment added *now* is labeled **[EXPLORATORY]** in the paper unless
already pre-registered **[PRE]**. Expectations for exploratory runs are pre-stated
in this file *before* execution — that statement is our pre-registration for them.

---

## 0. The design matrix (why these attacks and not others)

**The displacement axis is activation-space displacement ‖Δx‖ at the probed layer**
(perturbed activation minus the same image's clean activation, mean-pooled rep).
Input-space L2 is a *knob we turn*; ‖Δx‖ is the *variable the thesis is about*.
The two must never be conflated (C-1): every run measures and reports both, and the
input-L2 → ‖Δx‖ relationship (per-family amplification) is itself a reported object.

The thesis predicts detectability depends on **‖Δx‖** and is invariant to
**functional adversarialness** (does the perturbation flip the label?).

| Functional adversarialness \ ‖Δx‖ (activation) | High | Low |
|---|---|---|
| **Adversarial (flips label on our model)** | FGSM ✓ · PGD [PRE, pending] | **EMPTY CELL — CW/DeepFool is the *candidate*: low input-norm guaranteed, low ‖Δx‖ is a hypothesis to measure (see E7)** |
| **Non-adversarial** | 4 benign families ✓ (realized ‖Δx‖ unmeasured) | stego ✓ (reframe: control, not attack) |
| **Adversarial for another model** | transfer attack (deferred, post-v2) | — |

Thesis prediction: detectability is a function of the *column* only. Any perturbation
that breaks row-invariance breaks the thesis. Note the CW cell is written as a
candidate, not a fact: minimal input norm does not guarantee minimal activation
displacement — the network may amplify adversarial directions (E7, branch c).

Reframe to adopt in the paper: **stego is a low-displacement structured control**,
not an "attack" — nothing shows it flips labels. The low-displacement *adversarial*
anchor becomes CW/DeepFool (E7), contingent on its measured ‖Δx‖.

---

## Tier 1 — gates the paper (must run before submission)

### E1 — v2 H2 re-run: verified matched-L2 at non-saturated ε  [PENDING-V2, closes R-C1]
- **Design:** re-run H2 at ε ≈ 0.004 (AUC 0.932 regime, headroom on both sides).
  First *measure* FGSM realized per-image input-L2 at ε=0.004; recalibrate the four
  benign families to that value (±20% band). Emit realized per-family input-L2 +
  FGSM L2 into `metrics.json` **and per-example ‖Δx‖ at each probed layer** (feeds
  E5); clean-alignment guard on. Grouped-CV, canonical layer `mlp_10` (ideally all
  six layers).
- **C-3 — additive, not a substitution:** the pre-registered H2 gate at ε=0.012
  stands as reported (gate fails; that outcome is untouched). The ε=0.004 run is an
  **[EXPLORATORY]** supplement that gives the gap headroom; the paper reports both,
  clearly labeled. No frozen criterion is re-evaluated on the new run.
- **Calibration note (C-2 consequence):** input-L2 calibration is kept as
  pre-specified (closes R-C1 as designed). It does *not* need to become
  activation-space calibration: E5 conditions on measured per-example ‖Δx‖, so
  calibration only needs to produce **overlapping ‖Δx‖ supports** across families.
  Check support overlap immediately after the run; if a benign family's ‖Δx‖ range
  misses FGSM's entirely, recalibrate that family before analysis.
- **Falsification stakes:** if at ε=0.004 the FGSM–benign gap *widens* well beyond
  the ceiling-bound 0.06, adversarial specificity is back on the table and the
  paper's conclusion changes. That risk is the point.
- **Cost:** moderate (pipeline exists; new calibration + one crossval run).

### E2 — full decomposition table at sub-saturated ε  [EXPLORATORY — required by the ceiling problem]
- **Design:** re-run Table 1 (x, z, x̂, r + scalar controls, six layers) with FGSM
  at ε=0.004 instead of 0.012; stego unchanged. Report with E4's variance treatment.
- **Why:** at AUC 1.000 everywhere, "z never exceeds x" (L2) and "layer-0 refutes
  late-semantic" (L3) have no discriminative power — comparisons against a ceiling
  are vacuous. Sub-saturation restores meaning to both the representation
  comparison and the layer profile.
- **Falsification stakes:** if z > x at sub-saturation, "SAE not load-bearing"
  falls. If deep layers ≫ layer 0, the low-level-cue reading weakens.
- **Cost:** low (existing pipeline, one new attack strength).

### E3 — attack success rates + success-conditioned AUC  [EXPLORATORY]
- **Design:** report classifier flip-rate per ε for the whole H1 sweep; compute
  detection AUC separately on {successful, unsuccessful} adversarial subsets at
  each ε (grouped-CV unchanged).
- **Power caveat (I-3):** the conditioned comparison only has power in the ε band
  where both subsets coexist with adequate n (mid-ε; at low ε almost nothing
  succeeds, at high ε almost everything does). Report n per subset per ε and
  restrict inference to that band; outside it, report descriptively only.
- **Why:** the monotone AUC(ε) curve is currently consistent with "detector reads
  structure, and structure scales with ε". If AUC is indistinguishable between
  successful and unsuccessful perturbations at the same ε (within the powered
  band), the magnitude reading wins directly.
- **Cost:** near-zero (re-read predictions from existing runs or one inference pass).

### E4 — statistical-rigor package  [EXPLORATORY — reporting + controls]
Fold-std alone is not enough for a negative-result paper: the 5 folds share one
seed, one SAE, one attack draw — they are not independent and understate variance
(I-1). Three components:
- **(a) Honest variance for headline numbers:** ≥2–3 full seeds (SAE retrain +
  attack regeneration) for the title numbers (canonical layer, FGSM/benign/stego
  headline AUCs and the H2 gap); **bootstrap over source images** for everything
  else. Report a **CI for the gap itself** (paired bootstrap over source images),
  not just per-AUC intervals.
- **(b) Null control — clean-vs-clean:** two independent realizations of the
  preprocessing pipeline for the same images → detection AUC must be ≈0.5. For a
  paper asserting "stego is at chance", showing the pipeline yields chance when it
  must is decisive. Cost ~zero.
- **(c) Null control — label permutation:** permute clean/perturbed labels within
  source-image groups → AUC distribution centered at 0.5; locates our observed
  values against a true null. Cost ~zero.
- **Cost:** (b),(c) ~zero; (a) moderate (SAE retrains dominate — restrict multi-seed
  to the canonical layer and headline tasks).

### E5 — the direct test: score–displacement **overlap** across families  [EXPLORATORY — the title's figure]
- **Object (C-2):** AUC is a set-level metric — the plotted object is the
  **per-example detector score** vs **per-example ‖Δx‖** (paired to the same
  image's clean activation), pooled across all conditions (FGSM per ε, each benign
  family, stego; later PGD/CW/transfer). AUC appears only as a per-bin summary.
- **Framing (C-2):** that score rises with ‖Δx‖ is near-tautological for a
  magnitude detector. The informative content is **collapse**: benign and
  adversarial examples of equal ‖Δx‖ receive the same score — one curve, not
  family-separated curves. E5 is an overlap test, not a correlation test.
- **Statistical form:** fit score ~ f(‖Δx‖) (monotone/spline); test whether family
  identity adds explanatory power over the residuals (nested comparison). No added
  power ⇒ collapse ⇒ thesis demonstrated at the mechanism level. Requires
  overlapping ‖Δx‖ supports (checked in E1).
- **Depends on:** E1's per-example ‖Δx‖ emission.
- **Cost:** low once E1 lands.

---

## Tier 2 — closes known weak links (paper scope)

### E6 — PGD ε-sweep  [PRE — pre-registered, config exists: config/attack/pgd.yaml]
- **Design:** PGD (20 steps) sweep including the sub-saturated regime; measure
  realized input-L2 **and ‖Δx‖** per ε; success rates (E3 applies).
- **Why:** (a) pre-registered as "the most rigorous H1 test" — it must run or its
  absence must be explained; (b) bonus comparison: PGD vs FGSM at *matched measured
  ‖Δx‖* is itself a structure-vs-magnitude test — PGD packs more adversarial
  optimization per unit displacement; under the thesis it should be **no more
  detectable** than FGSM at equal ‖Δx‖.
- **Pre-stated expectation:** PGD lands on the same E5 curve as FGSM.
- **Cost:** low-moderate (config exists).

### E7 — minimal-norm attack: Carlini–Wagner L2 (or DeepFool)  [EXPLORATORY — the empty-cell candidate]
- **Design:** CW-L2 (or DeepFool as cheaper fallback) on the same 1600 source
  images; report success rate (≈100% by construction), realized input-L2
  distribution, **measured per-example ‖Δx‖ at each probed layer**, detection AUC
  across the six layers, and position on the E5 curve.
- **Why:** the only *successful* candidate for the low-displacement adversarial
  cell. Also repairs the stego-anchor weakness (stego is not functionally
  adversarial; CW is).
- **Pre-stated expectations (C-1 — stated in activation space, declared before running):**
  - **(a) Thesis-supporting:** CW flips ≥95% of labels with **‖Δx‖ small** (below
    the benign families' range at the probed layer) and detection AUC stays ≤ ~0.6
    at every layer, on-curve in E5 → the strongest possible support: a real attack
    the detector cannot see, because nothing moved.
  - **(b) Thesis-falsifying:** **‖Δx‖ small AND detection AUC ≥ ~0.8** at any
    layer → adversarial structure is visible to the probe beyond displacement;
    the paper's conclusion changes, not the criterion.
  - **(c) Neither (amplification):** input-L2 tiny but **‖Δx‖ large** (the network
    amplifies adversarial directions) and CW is detectable → *consistent* with the
    thesis about what the detector reads (it fires because the activation moved),
    while revealing that the *cause* of the displacement is structural. Not a
    falsification — a finding about where displacement comes from; report as such.
- **Cost:** moderate (new attack implementation via torchattacks/foolbox; CV
  pipeline reused).

### E8 — Mahalanobis-on-raw-activations baseline (Lee et al. 2018)  [PRE — "mandatory" in RELATED_WORK.md]
- **Design:** class-conditional Gaussian + Mahalanobis score on the same mean-pooled
  activations, same grouped splits; compare against logistic-probe AUCs across all
  tasks/layers.
- **Why:** anchors us to the classical detection literature; if a generic
  off-manifold distance reproduces our numbers everywhere, that is independent
  support for the generic-displacement reading.
- **Cost:** low.

### E9 — token-resolved probe on stego  [EXPLORATORY — defends L4]
- **Design:** on existing stego activations, probe without mean-pooling: CLS token
  alone, max-over-tokens score, and/or per-token probe at the watermark location.
- **Why:** the obvious objection to L4 is that mean-pooling erases a *localized*
  perturbation by construction, making stego's chance-level AUC an instrument
  artifact rather than evidence about magnitude. If stego stays undetectable
  without pooling, L4 is safe; if it becomes detectable, L4 must be rescoped to
  the pooled instrument (and CW carries the low-displacement anchor alone).
- **Cost:** low (activations already on disk).

### E12 — head-subspace (j-space) decomposition  [EXPLORATORY — promoted to paper scope; the mechanism test]
- **Definition (Breno):** j-space at a probed layer = row space of the Jacobian of
  the logits w.r.t. that layer's (mean-pooled) activation, J = ∂logits/∂x.
  Decompose Δx = Δx∥ (in row-space of J) + Δx⊥ (orthogonal complement). Rank of
  the meaningful subspace ≤ C−1 = 9 (softmax shift invariance) in 768 dims.
- **Two-stage design (technical refinement):**
  - **E12a — head input (exact):** at the representation the linear head consumes,
    J = W literally; the decomposition is exact, global, and unambiguous. Run first.
  - **E12b — probed mid-layers (local):** at `mlp_k`, J depends on the input
    (local linearization through downstream blocks); evaluate J per example at the
    clean activation (≤10 backward passes per image). Same decomposition,
    per-example subspace.
- **Pre-stated prediction (thesis):** ‖Δx∥‖ ≪ ‖Δx⊥‖ for all perturbation
  families, and the detector's signal lives in Δx⊥ — the detector does not even
  look at the part of the displacement that constitutes the attack.
- **Test (stronger than regression — projection ablation):** train/evaluate the
  detector on (i) full Δx features, (ii) Δx⊥-only, (iii) Δx∥-only.
  Thesis-supporting: AUC(ii) ≈ AUC(i) and AUC(iii) near chance.
  Thesis-challenging: AUC(iii) high — the detector reads the functional direction.
- **Why in the paper:** cheapest direct test of the *mechanism* claim; connects to
  Breno's Jacobian-space line for ViTs; complements E5 (E5 shows score tracks
  ‖Δx‖ family-blind; E12 shows *which part* of Δx carries the score).
- **Cost:** low-moderate (E12a near-free; E12b needs per-example Jacobians).

### E15 — native-resolution replication: ImageNet val, core tables  [EXPLORATORY — kills "toy dataset" + the degenerate-manifold confound]
- **Why:** the current setup (CIFAR-10 upsampled 32→224 through an ImageNet
  backbone) is vulnerable on two fronts: (a) external — single, small, peculiar
  dataset under a title about ViTs in general, and side-by-side with SAEgis's
  native-resolution domains; (b) **internal** — the upsampled clean manifold is
  blurry/low-frequency, so *any* high-frequency perturbation is trivially
  off-manifold; the whole result pattern could be setup-specific ("blur, not
  meaning"). E15 addresses both at once.
- **Structural shortcut:** the backbone is ImageNet-pretrained — **no head
  training needed**. Use the original ViT-B/16 ImageNet-1k classifier out of the
  box on ~1600 ImageNet val source images.
- **Design:** retrain the SAE on clean ImageNet activations (canonical layer
  minimum; six layers if budget allows); FGSM at sub-saturated ε + the four benign
  families recalibrated; stego control; decomposition table + H2 core under the
  same grouped-CV protocol, with E4's variance treatment and ‖Δx‖ emission.
- **Pre-stated expectation:** the qualitative pattern reproduces (raw x
  sufficient, z never above x, detectability tracks ‖Δx‖, benign families
  comparably detectable at matched displacement). If it does *not* reproduce, the
  CIFAR result is setup-specific and the paper's scope must shrink accordingly.
- **Priority:** below the v2 gates (E1/E2/E5), above everything in Tier 3. If only
  one addition fits the compute budget, E15 wins over any Tier-3 item.
- **Cost:** moderate (≈ E1-scale: one SAE retrain + attack generation + existing
  CV pipeline; no head training).

---

## Tier 3 — deferred post-v2 (decided 2026-07-21: not in this paper)

### E10 — transfer attack (adversarial-for-another-model)
Perturbations optimized against an external encoder (e.g., CLIP or an independently
trained ViT), presented to our classifier. Genuine adversarial structure, zero
functional adversarialness for our model. Prediction: lands on the benign side of
the E5 curve at matched ‖Δx‖ — elegant Degree-3 evidence. Only interpretable after
E1/E5 exist. **Deferred.**

### E11 — adversarial patch (localized, high local L2)
Successful localized attack with small *pooled* displacement. Tests whether the
magnitude detector is evadable by spatial concentration — a deployment-relevant
implication. Complements E9. **Deferred.**

### E13 — non-linear / non-pooled probe (full version)
MLP probe + token-level features across tasks — upgrades "we don't see fine
structure" toward "it isn't there" (§Limitations already promises this direction).
E9 and E12 cover the paper's immediate needs; full version is thesis material.

### E14 — semantic morph: on-manifold generative attack (Breno, 2026-07)  [DEFERRED — flagship of the next chapter/paper] ⚑
- **Idea:** use a generative editor to morph each image *toward another class*
  (dog → dog-with-cat-features) at varying strength λ — a perturbation whose
  nature is semantic: the mirror image of FGSM (meaning with on-manifold
  displacement vs magnitude with no meaning). If the detector fires on FGSM and
  stays silent on a morph that actually flips the classifier, that is a **double
  dissociation** — the strongest possible form of "magnitude, not meaning".
- **Key conceptual payoff:** the morph is the only perturbation that
  **decorrelates ‖Δx‖ from off-manifoldness** (large ‖Δx‖ — the activation
  travels toward the target-class region — but small off-manifold component: the
  clean-trained SAE reconstructs it well, small r). All current families confound
  the two, so E5 cannot tell "reads raw ‖Δx‖" from "reads off-manifold
  displacement". The two readings make *opposite* predictions here: raw-‖Δx‖
  reader → morph detected; off-manifold reader → morph invisible. Either outcome
  sharpens "magnitude" into the precise variable the detector reads.
- **Mandatory controls:** (1) generator fingerprints — the clean side of the
  detection task must be the *identity reconstruction by the same generator*
  (dog→dog), never the original image (generated-image-detection literature:
  generator artifacts are trivially detectable); (2) label validity — sweep λ
  with two curves, target-model flip rate and perceptual label (human or an
  independent proxy); the valid attack regime is where the perceptual label holds
  and the target flips; (3) distribution clash — our CIFAR-upsampled clean set is
  blurry, generator output is sharp; this experiment wants native-resolution data
  (ImageNet subset), i.e., new head/SAE/calibration. Thesis-scale cost.
- **Positioning:** the attack itself is not novel (unrestricted adversarial
  examples — Song et al. 2018; semantic adversarial attacks; on/off-manifold —
  Stutz et al. 2019); the novelty is its use as a *characterization instrument*
  and the ‖Δx‖ × off-manifold dissociation.
- **This paper:** one future-work paragraph stating the dissociation test.

**Out of scope for this paper:** E14 execution (above), VLM extension.

---

## Execution order & dependencies

```
E3, E4(b,c), E9       — immediate, near-zero cost, no dependencies
E2, E12a              — immediate (one new attack strength; W is on disk)
E1                    — the v2 gate; measure FGSM L2@0.004 first, recalibrate benigns,
                        check ‖Δx‖ support overlap across families
E4(a)                 — seeds/bootstrap alongside E1/E2 reruns
E5                    — after E1 (per-example ‖Δx‖ emission); the paper's key figure
E6 (PGD), E8, E12b    — parallel to E1
E7 (CW)               — after E5 infra exists, so its result lands on the curve
E15 (ImageNet)        — parallel to E7 (independent pipeline; SAE retrain is the long pole)
E10, E11, E13         — post-v2 / thesis
```

## Decision log
- **2026-07-21 (Breno):** E12 promoted to paper scope with the Jacobian row-space
  definition; E10/E11 deferred post-v2; displacement axis fixed to activation
  space; E1 confirmed additive to the frozen ε=0.012 gate; statistical package
  (multi-seed/bootstrap + gap CI + null controls) required for headline numbers.
- **2026-07-21 (Breno, voice):** E14 (semantic morph, on-manifold generative
  attack) added as deferred flagship of the next chapter/paper; in this paper it
  gets a future-work paragraph framing the ‖Δx‖ × off-manifold dissociation.
- **2026-07-21 (Breno):** venue pivoted from NeurIPS 2026 workshop to **AAAI 2027
  main track**; E15 (native-resolution ImageNet replication) added at
  above-Tier-3 priority. ⚠ AAAI-27 deadlines: abstracts 2026-07-21 (AoE), full
  papers 2026-07-28, supplementary 2026-07-31 — this cycle cannot fit the Tier-1
  gates; venue/cycle feasibility is an open decision (see below).
- **Open — venue cycle (Breno ⚑):** whether to (a) submit an abstract now and
  attempt the 07-28 cycle with the paper as-is (central claim still PENDING-V2 —
  high rejection risk at main-track rigor), (b) target the next suitable
  main-venue deadline (e.g., ICLR 2027, historically late September — enough for
  Tier 1 + E6/E8/E12 + likely E15), or (c) AAAI 2028 / other. The experiment plan
  is venue-independent; only the cut line moves.
- **Open:** scope of *reporting* (which exploratory runs make the main text vs
  appendix) decided at write-up time by Breno.

## Paper-side consequences already known
- Reframe stego as *control*, not attack (Setup + Table 1 caption).
- Add the design matrix (§0) as a table or figure — with the ‖Δx‖ axis explicitly
  activation-space; it doubles as the experimental-design justification.
- New attacks/analyses appear labeled [EXPLORATORY] with the pre-stated
  expectations above; frozen gates unchanged; the ε=0.012 H2 gate result is
  reported as pre-registered alongside the exploratory ε=0.004 supplement.
- E5's figure caption must state the overlap framing ("one curve, family-blind"),
  not a correlation claim.

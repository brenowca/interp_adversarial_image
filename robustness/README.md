Adversarial robustness starter plan
==================================

This repository is set up to evaluate open multimodal/vision models against a small, diverse attack set. It covers five threat models: Lp-bounded white-box, common corruptions, natural/OOD adversarials, patch/physical-lite, and multimodal text-image mismatch (optional).

Attack/benchmark matrix
-----------------------

| Benchmark / attack                          | Threat model                      | Target domain      | Primary metrics                                                                 | Notes                                                                           |
|---------------------------------------------|-----------------------------------|--------------------|---------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| AutoAttack (APGD-CE/DLR, FAB, Square)       | Lp-bounded (L∞/L2), white-box     | Classification     | Robust accuracy, attack success rate (ASR), margin drop, confidence shift       | Strong default for untargeted attacks; Square covers score-based black-box.     |
| PGD/FGSM baselines                          | Lp-bounded (L∞/L2), white-box     | Classification     | Robust accuracy, ASR                                                            | Fast sanity checks, verify gradients not masked.                                |
| Transfer from surrogate (e.g., OpenCLIP-H)  | Lp-bounded, black-box transfer    | Classification/VLM | Transfer ASR, robust accuracy                                                   | Works for closed/quantized VLMs where gradients are unavailable.                |
| ImageNet-C                                  | Common corruptions (noise/blur/…) | Classification     | Top-1/Top-5 accuracy per corruption/severity; mean Corruption Error (mCE)       | No optimization; stress-tests data pre-processing and invariances.              |
| ImageNet-A                                  | Natural adversarial examples      | Classification     | Top-1/Top-5 accuracy; overconfidence rate                                        | Hard real-world images; no ε budget.                                            |
| ImageNet-O                                  | Out-of-distribution               | Classification     | OOD detection AUROC; misclassification rate                                      | Measures spurious confidence on unseen classes.                                 |
| Patch attack (AdvPatch-style)               | Localized, printable              | Classification/VLM | ASR under patch; clean vs patched accuracy; patch success vs location           | Covers physical-lite threat model; can be universal patch.                      |
| Multimodal caption/prompt attacks (optional)| Text-image mismatch               | VLM (VQA/caption)  | Exact match/F1 on answers; targeted ASR (outputs attacker phrase); BLEU/CIDEr   | Small curated set (e.g., COCO-Adv/Flickr-Adv) to probe alignment robustness.    |

Minimal evaluation order
------------------------

1. Lp-bounded: AutoAttack (ε=4/255 L∞) on a surrogate and transfer to each model; optionally run PGD directly where gradients are available.  
2. Corruptions: ImageNet-C, severity 1–5, report mCE.  
3. Natural/OOD: ImageNet-A and ImageNet-O.  
4. Patch-lite: universal patch optimized on a small training split; test digitally.  
5. (Optional) Multimodal text-image mismatch for VLMs.

Metrics to log per example
--------------------------

`{model_id, attack_id, dataset, eps, step, clean_pred, adv_pred, clean_conf, adv_conf, success, lpips, ssim, timestamp, seed, runtime_ms}`  
Store as Parquet/CSV for aggregation; keep hashes/paths for adv examples if saving images.

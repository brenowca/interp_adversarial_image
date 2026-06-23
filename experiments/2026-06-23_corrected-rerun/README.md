# 2026-06-23 — Corrected re-run (H1 + H2 under the canonical protocol)

**Status:** scaffold (sbatch pronto, NÃO submetido).

Re-deriva **H1** (curva ε) e **H2** (gate matched-L2) sob o **protocolo de detecção
corrigido** (rewire P3–P7, commit `6323d1d`), no **head de maio** (val_acc 0.952),
camada canônica `encoder_layer_10`. Fecha o passo P8.

## Por que existe

Os números canônicos das Fases 2/3 foram medidos com um protocolo defeituoso —
**in-sample**, **pooled** (clean vs {fgsm,stego}), **sem padronização**, detector
**sub-otimizado** — e em parte no **head de abril** (sobrescrito). O rewire
substituiu isso por: grouped k-fold CV por imagem-fonte, **per-família**,
padronizado, logística convergida, gate H2 com `auc_on_fgsm` **isolado**, e
seleção de camada **honesta** (`--target-layer`, mata o bug first-key). Este
experimento aplica o pipeline corrigido de ponta a ponta, num head só.

Validações prévias (smokes): mlp_10 fgsm **0.9997±0.0005**, stego **0.519** —
o "0.65" histórico era artefato de pooling + protocolo, não fraqueza da detecção.

## O que roda (sbatch/job.sh)

1. **Worktree @ SHA `6323d1d`** (código corrigido congelado) em `$SCRATCH`;
   symlink do head de maio + `data/` (gitignored, ausentes no checkout).
2. **H1** — `magnitude_sweep.sh` (8 ε: 0.001→0.032): por ε, FGSM → collect →
   SAE clean-only (`--target-layer encoder_layer_10`) → eval grouped-CV
   per-família. Produz `outputs/h1_sweep/magnitude_sweep_metrics.csv`.
3. **H2** — `cross_validation.sh`: reusa o SAE + latents clean/fgsm do run
   ε=0.012, gera os 4 benignos matched-L2, encoda pelo **mesmo** SAE, eval
   isolado grouped-CV + `h2_gate`. Produz `outputs/h2_crossval/metrics.json`.

## Parâmetros (ver params.yaml)

- Head: `outputs/checkpoints/vit_b16_cifar10.pt` (maio, val_acc 0.952), seed 42.
- Camada: `encoder.layers.encoder_layer_10.mlp`. SAE vanilla clean-only, latent 1024.
- ε: {0.001, 0.002, 0.004, 0.008, 0.012, 0.016, 0.024, 0.032}. MAX_BATCHES=50.
- Benignos matched-L2: gaussian_noise/blur, jpeg, random_dropout. Grouped 5-fold.

## Custo

~1 GPU-h (ViT-B), wall ~1 h numa 4090. Abaixo do guardrail de 4 GPU-h.

## Saídas esperadas

- `outputs/h1_sweep/magnitude_sweep_metrics.csv` — AUC(ε) corrigido (testa H1:
  ρ(ε,AUC), invariância). Compare com o histórico 0.65→0.86.
- `outputs/h2_crossval/metrics.json` — per-família + gate H2 (fgsm isolado vs
  max benigno). Compare com o histórico gap=0.12.
- Intermediários pesados (attacks/activations/latents) ficam em `outputs/`
  (gitignored, reprodutíveis).

## Depois do run

Consolidar os números corrigidos e atualizar RESEARCH_LOG / D3b_RESULTS / glossário.
A leitura para H1/H2 (o que muda na tese) é conversa com os orientadores
(guardrail 4) — este experimento entrega os números, não a interpretação.

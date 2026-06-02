# sae-topk-mlp11

**Criado em**: 2026-06-01T17:50:00-03:00
**Por**: bwsrdcarvalho em PCAD/UFRGS
**Código base**: branch `main` @ `301af409a630f04d5525110dbf06a432c6578973` de `~/repos/interp_adversarial_image`

## Hipótese / Pergunta

D3.b — A **parametrização do SAE** é o gargalo? Substituindo o SAE vanilla (L1 penalty) por um TopK estrutural (k=128) sobre as **mesmas** ativações de ViT-B/16 mlp_11 (seed=42), conseguimos AUC maior?

## Setup

Pattern "derived experiment": reusa ativações upstream, roda apenas stages 3-5:
- Upstream: `experiments/2026-05-28_fgsm-layersweep/outputs/runs/activations_mlp11/` (vanilla baseline AUC=0.5468 sobre estas mesmas ativações)
- Estagios deste experimento:
  - `train_sae --sae-config config/sae/topk.yaml` (TopK k=128 latent_dim=1024)
  - `train_detector --detector-type logistic` (mesmo detector que o baseline)
  - `evaluate_detector --detector-type logistic`

**k=128** porque vanilla SAE empiricamente atinge L0≈130 no mlp_11 (Fase 1 tuning). Sparsity-matched → qualquer delta AUC isola a parametrização (estrutural vs L1-penalized), não a esparsidade total.

## Baseline pra comparação

| Setup | SAE type | k / L0 | AUC | PR-AUC |
|---|---|---|---|---|
| `2026-05-28_fgsm-layersweep` mlp_11 | vanilla (L1, coef=0.1) | L0=118.3 (empírico) | 0.5468 | 0.797 |
| **este experimento** mlp_11 | **TopK** | k=128 (estrutural) | **0.5990** | **0.8242** |

Delta AUC = **+0.0522** com mesmas latents upstream — isola a parametrização (estrutural vs L1).

## Como rodar

```bash
sbatch ~/repos/interp_adversarial_image/experiments/2026-06-01_sae-topk-mlp11/sbatch/job.sh
```

## Resultados

Job `791436` em `poti3` (RTX 4070), **49s elapsed**, exit 0:0. Single task (derived: só estágios 3-5).

| SAE | k / coef | AUC    | PR-AUC | acc    | L0    | FVE   | dead    | Elapsed |
|-----|---|--------|--------|--------|-------|-------|---------|---------|
| TopK | k=128 | 0.5990 | 0.8242 | 0.778  | 128.0 | 0.957 | **45.8%** | 00:00:49 |

## SAE health gates

- FVE = 0.957 ✓ (gate >0.9; **acima do vanilla 0.948**)
- L0 = 128.0 ✓ (gate <205; igual a `k` por construção)
- dead features = **45.8% ❌** (gate <30%; **vanilla era 28.2%**, agora muito acima)

A esparsidade estrutural do TopK reservou exatamente k=128 features ativas mas concentrou em poucas — quase metade do dicionário (1024 latentes) nunca foi escolhida pelo top-k em nenhuma amostra. Reporto, não interpreto.

## Side-by-side (mesmas ativações upstream)

| Métrica | Vanilla (L1, coef=0.1) | TopK (k=128) | Delta |
|---|---|---|---|
| AUC | 0.5468 | 0.5990 | **+0.0522** |
| PR-AUC | 0.797 | 0.824 | +0.027 |
| acc | 0.778 | 0.778 | 0 |
| FVE | 0.948 | 0.957 | +0.009 |
| L0 | 118.3 | 128.0 | +9.7 |
| dead | 28.2% | 45.8% | +17.6 pp |
| SAE health passa | ✓ | ❌ (dead) | — |

## Notas

- Wall total 49s (1.5s SAE training, 4s detector, 2s eval, resto overhead de Python imports + worktree).
- Pre-flight loaded `TopKSparseAutoencoder` corretamente do worktree no SHA registrado.
- L0=128 confere com k=128 por construção (verificação inline no commit `301af40`).
- Dead 45.8% é o único gate failing — vale ressaltar pra conversa metodológica com orientadores: TopK funciona mas com latent_dim=1024 e k=128 talvez seja overparameterizado.

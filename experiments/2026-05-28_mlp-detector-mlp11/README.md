# mlp-detector-mlp11

**Criado em**: 2026-05-28T18:33:14-03:00
**Por**: bwsrdcarvalho em PCAD/UFRGS
**Código base**: branch `main` @ `19190fa4570fc984502b4e18ac0c1a9e4edec135` de `~/repos/interp_adversarial_image`

## Hipótese / Pergunta

D3.b — A **capacidade do detector** é o gargalo? Substituindo o detector linear (logistic regression) por um MLP não-linear (hidden_dim=256, default da `base.yaml`) sobre as **mesmas** SAE latents de mlp_11 (seed=42), conseguimos AUC maior?

## Setup

Reuso de artefatos do `2026-05-28_fgsm-layersweep/outputs/runs/sae_mlp11/`:
- SAE treinada sobre ativações limpas de mlp_11 (seed=42, ε=0.012)
- SAE health passou todos os gates (FVE=0.948, L0=118.3, dead=28.2%)
- Latents pré-encodadas em `clean/`, `fgsm/`, `stego/`, `latents_all.pt`

**Apenas dois estágios rodam** (4 e 5 do pipeline):
- `train_detector --detector-type mlp` (vs anteriormente `logistic`)
- `evaluate_detector --detector-type mlp`

Tudo o mais idêntico ao layer-sweep mlp_11.

## Baseline pra comparação

| Setup | detector | AUC | PR-AUC |
|---|---|---|---|
| `2026-05-28_fgsm-layersweep` mlp_11 | logistic | 0.5468 | 0.797 |
| **este experimento** mlp_11 | mlp (h=256) | **0.6845** | **0.894** |

**Delta AUC = +0.1377** sobre as mesmas latents do SAE mlp_11. Reporto sem interpretar.

## Como rodar

```bash
sbatch ~/repos/interp_adversarial_image/experiments/2026-05-28_mlp-detector-mlp11/sbatch/job.sh
```

## Resultados

Job `789022` em `cidia`, 00:00:16 elapsed total. Exit 0.

| Detector | AUC    | PR-AUC | acc    | Elapsed |
|----------|--------|--------|--------|---------|
| MLP (h=256) | 0.6845 | 0.894  | 0.778  | 00:00:16 |

**Treino do detector (5 épocas em CUDA):**
```
Epoch 0 | loss=0.4361
Epoch 1 | loss=0.5507   ← loss não-monotônico nas primeiras épocas
Epoch 2 | loss=0.5388     (small batches; AUC é a métrica que importa)
Epoch 3 | loss=0.5331
Epoch 4 | loss=0.5254
```

## Notas

- Reuso correto: ambos linear e MLP comeram exatamente os mesmos `latents/` (clean+fgsm+stego). Comparação apple-to-apple.
- Job foi MUITO rápido (16s wall) porque só rodam estágios 4-5; sem regenerar attacks/activations/SAE.
- Convenção "experiments dentro do source repo, código via SHA worktree, upstream artefatos por path absoluto" funcionou bem pra experimentos derivados como este.

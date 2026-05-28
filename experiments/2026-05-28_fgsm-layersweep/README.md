# fgsm-layersweep

**Criado em**: 2026-05-28T15:56:31-03:00
**Por**: bwsrdcarvalho em PCAD/UFRGS
**Código base**: branch `main` @ `d3c0ade8ffef5c68d853b407a7437b5c90c0d7de` de `~/repos/interp_adversarial_image`

## Hipótese / Pergunta

D3.b — A localização da camada onde o SAE/detector opera muda o sinal de H1/H2? Detector linear sobre SAE latents em **camadas espaçadas** (mlp_0, mlp_3, mlp_6, mlp_9, mlp_11) com seed fixa (42). Se o sinal melhorar em camadas mais cedo ou tarde, isso reabre H2 (a falsificação das Fases 0-3 foi específica à camada 11).

## Setup

Variação mínima sobre o pipeline das Fases 0-3 — só a camada-alvo do SAE+detector muda. Seed fixa elimina ruído entre tasks.

- Modelo: ViT-B/16 IN-1k + linear probe head CIFAR-10 (val_acc 0.9520, ckpt em `outputs/checkpoints/vit_b16_cifar10.pt`)
- Dataset: CIFAR-10
- Ataque: FGSM-L∞, ε=0.012 (anchor matched-L2)
- Camadas alvo (uma por task): **mlp_0, mlp_3, mlp_6, mlp_9, mlp_11**
- Seed: **42** (fixo)
- SAE: vanilla `config/sae/default.yaml`, treinado clean-only
- Detector: logistic regression sobre latents do SAE
- **MAX_BATCHES=50** (piso seguro)

Compare com `~/repos/interp_adversarial_image/experiments/2026-05-28_fgsm-multiseed-mlp11/` (mesma camada mlp_11 — mas lá com 5 seeds e target_layers=[mlp_10, mlp_11] combinados pelo detector).

## Como rodar

```bash
sbatch ~/repos/interp_adversarial_image/experiments/2026-05-28_fgsm-layersweep/sbatch/array.sh
```

## Resultados

Array job `788995` concluído 2026-05-28 16:00→16:22 (~22 min wall total, 5 tasks serial em cidia). Todos exit 0:0.

| Layer  | AUC    | PR-AUC | acc    | L0    | FVE   | dead  | health | Elapsed |
|--------|--------|--------|--------|-------|-------|-------|--------|---------|
| mlp_0  | 0.6799 | 0.880  | 0.778  | 106.5 | **0.752** | **38.3%** | ❌    | 4:15    |
| mlp_3  | 0.7203 | 0.916  | 0.778  | **207.5** | **0.788** | 1.3%  | ❌    | 4:24    |
| mlp_6  | 0.7172 | 0.915  | 0.778  | **261.9** | **0.720** | 0.1%  | ❌    | 4:45    |
| mlp_9  | 0.6707 | 0.883  | 0.778  | 161.9 | **0.698** | 3.0%  | ❌    | 4:23    |
| **mlp_11** | **0.5468** | 0.797  | 0.778  | 118.3 | 0.948 | 28.2% | **✅**| 4:39    |

(negrito em FVE/L0/dead = violação do gate; gates: FVE>0.9, L0<205, dead<30%)

**Observação factual** (sem interpretação — para a conversa com orientadores):
- Apenas **mlp_11** passou todos os SAE health gates.
- mlp_11 também teve a **menor AUC** das 5 camadas (0.547, próximo de random=0.5).
- Camadas intermediárias (mlp_3, mlp_6) tiveram as maiores AUCs (~0.72) mas falharam FVE e L0.
- mlp_0 tem o maior `dead features` (38.3%) e menor L0 (106.5).
- L0 cresce de mlp_0 → mlp_6 (106→262), depois recua em mlp_9 (162) e mlp_11 (118).

**Comparação numérica com `2026-05-28_fgsm-multiseed-mlp11`** (mesmo SHA `d3c0ade`, mesma seed=42):
| Setup | target_layers | AUC |
|---|---|---|
| multiseed seed=42 | [mlp_10, mlp_11] combinados pelo detector | 0.6361 |
| layersweep mlp_11 | [mlp_11] só | **0.5468** |

Diferença = 0.089 pp. Reporto sem interpretar.

Artefatos arquivados em `outputs/runs/eval_mlp{0,3,6,9,11}/metrics.json`. Heavy artefatos (~28 GB total: attacks, activations, sae/latents) gitignored.

## Notas

- 5 tasks em ~22 min wall — cidia serial novamente. Tempo médio 4:30/task.
- Per-task override de `target_layers` usou Python+PyYAML no worktree (sed não funciona pra lista YAML multi-linha). Sobrescreveu tanto `config/model/vit_b16.yaml` quanto `config/base.yaml`.
- Convenção "experiments dentro do source repo + git worktree @ SHA" funcionou (segunda aplicação após `fgsm-multiseed-mlp11`).

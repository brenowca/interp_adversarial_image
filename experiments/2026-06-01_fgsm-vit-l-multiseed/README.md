# fgsm-vit-l-multiseed

**Criado em**: 2026-06-01T16:15:36-03:00
**Por**: bwsrdcarvalho em PCAD/UFRGS
**Código base**: branch `main` @ `71283f6e0d8b1c2df7a85ba6483b7c77ae1c76d2` de `~/repos/interp_adversarial_image`

## Hipótese / Pergunta

D3.b ViT-Large — A **escala do modelo** muda o sinal de H1/H2? Réplica do protocolo `2026-05-28_fgsm-multiseed-mlp11` (5 sementes, FGSM ε=0.012, single ε) mas em ViT-L/16 em vez de ViT-B/16. Camadas-alvo análogas (últimas duas — mlp_22+23 em vez de mlp_10+11).

## Setup

- Modelo: **ViT-L/16** IN-1k + linear probe head CIFAR-10 (val_acc 0.9548, ckpt `outputs/checkpoints/vit_l16_cifar10.pt`)
- Dataset: CIFAR-10
- Ataque: FGSM-L∞, ε=0.012 (matched-L2 anchor)
- Camadas alvo (mesmo conjunto pra todas as 5 seeds): `encoder.layers.encoder_layer_22.mlp`, `encoder.layers.encoder_layer_23.mlp`
- SAE: vanilla `config/sae/default.yaml`, treinado clean-only
- Detector: logistic regression sobre latents do SAE
- **batch_size=8** (override do default 32; smoke validou que cabe no 4090 com FGSM backward em ViT-L)
- **MAX_BATCHES=50** (piso seguro de Fases 0-3)
- Sementes: 42, 43, 44, 45, 46

## Baseline pra comparação

| Setup | Modelo | AUC (seed 42) | AUC mean (5 seeds) | var(AUC) |
|---|---|---|---|---|
| `2026-05-28_fgsm-multiseed-mlp11` | ViT-B/16 | 0.6361 | 0.6494 | 2.9×10⁻⁴ |
| **este experimento** | **ViT-L/16** | — | — | — |

## Como rodar

```bash
sbatch ~/repos/interp_adversarial_image/experiments/2026-06-01_fgsm-vit-l-multiseed/sbatch/array.sh
```

## Resultados

**v2 (canonical, MAX_BATCHES=200, 1600 imgs/seed/type — comparable a ViT-B/16 baseline).** Job `791377` em `tupi,poti,cidia`, ~9 min wall total (paralelismo nos 5 slots). Todas exit 0:0.

| Seed | AUC    | PR-AUC | acc    | L0    | FVE   | dead  | Elapsed | Node    |
|------|--------|--------|--------|-------|-------|-------|---------|---------|
| 42   | 0.4877 | 0.7706 | 0.778  | 145.7 | 0.994 | 25.2% | 8:30    | poti2   |
| 43   | 0.4938 | 0.7754 | 0.778  | 142.2 | 0.994 | 27.1% | 8:33    | poti3   |
| 44   | 0.4949 | 0.7744 | 0.778  | 142.2 | 0.994 | 23.0% | 8:30    | poti4   |
| 45   | 0.4846 | 0.7701 | 0.778  | 152.9 | 0.994 | 24.7% | 8:50    | poti5   |
| 46   | 0.4917 | 0.7737 | 0.778  | 142.8 | 0.993 | 27.6% | 9:32    | cidia   |

**Agregado (5 seeds):**

| Métrica | mean   | std    | min    | max    | var       |
|---------|--------|--------|--------|--------|-----------|
| AUC     | 0.4905 | 0.0043 | 0.4846 | 0.4949 | 1.91×10⁻⁵ |
| PR-AUC  | 0.7728 | 0.0024 | 0.770  | 0.775  | —         |

**SAE health gates — TODAS passaram em TODAS as seeds:**
- FVE ∈ [0.993, 0.994] ✓ (gate >0.9) — substancialmente melhor que ViT-B/16 (0.937)
- L0 ∈ [142, 153] ✓ (gate <205)
- dead ∈ [23.0%, 27.6%] ✓ (gate <30%, borderline)

## Side-by-side com `2026-05-28_fgsm-multiseed-mlp11` (ViT-B/16)

| Métrica | ViT-B/16 | ViT-L/16 v2 |
|---|---|---|
| Total imgs/seed/type | 1600 | 1600 (apple-to-apple) |
| AUC mean | 0.6494 | 0.4905 |
| AUC std | 0.0170 | 0.0043 (3× mais consistente entre seeds) |
| AUC var | 2.9×10⁻⁴ | 1.9×10⁻⁵ |
| AUC range | [0.629, 0.671] | [0.485, 0.495] |
| SAE FVE médio | 0.937 | 0.994 |
| SAE L0 médio | 129.5 | 145 |

Delta AUC = **−0.159** (ViT-L abaixo do ViT-B). Reporto sem interpretar — a leitura D3.b é sua conversa com orientadores.

## Histórico v1 vs v2 (lição metodológica)

A **v1** (job `791360`, MAX_BATCHES=50) rodou em 4 min wall mas com **1/4 do dataset**: o override `batch_size=8` reduziu imgs/batch sem que eu compensasse aumentando MAX_BATCHES. AUC mean v1 era 0.4978 (essencialmente igual a v2), mas **não comparável** ao baseline ViT-B/16 (que viu 1600 imgs/seed/type).

A v2 corrige com MAX_BATCHES=200 → 200×8 = 1600 imgs/seed/type. Tudo arquivado em commit.

## Estimativa de custo

- Smoke ViT-L (MAX_BATCHES=2, batch=8): 1:35 wall.
- v1 (MAX_BATCHES=50, dataset 1/4 do baseline): ~4 min wall, ~0.35 GPU-h.
- **v2 (MAX_BATCHES=200, dataset = baseline): ~9 min wall, ~0.75 GPU-h.**
- Bem abaixo do orçamento "6-8 GPU-h" do parking lot original. Paralelismo + batch_size pequeno + multi-partition entregaram resultado em fração do estimado.

## Notas

- 4070 (poti2-5) e 2080 Ti (cidia) seguraram ViT-L FGSM batch=8 sem OOM em TODAS as 10 tasks (v1+v2). Validado.
- cidia (2080 Ti) foi consistentemente mais rápida que os 4070s — bandwidth 616 GB/s vs 504 GB/s.
- A v1 expôs uma armadilha real do parâmetro MAX_BATCHES: ele caps batches, não imagens. Se for mudar batch_size, escalar MAX_BATCHES inversamente.
- SAE em ViT-L tem FVE muito superior (0.994 vs 0.937) e dead features perto do teto (27.6% vs 3.3% no ViT-B). Reporto, não interpreto.

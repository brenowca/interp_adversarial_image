# 2026-06-22 — Decomposição latents vs. reconstrução vs. resíduo

**Status:** planejado (não submetido). Scaffold de plano — registra o protocolo
antes de escrever o script de análise e o sbatch da extensão benigna.

**Direção:** operacionaliza a direção decidida no gate D3.b (RESEARCH_LOG
2026-06-03): *caracterizar a distribuição dos dados adversariais vs. dados de
treino no espaço de ativações/latents*. Aqui, especificamente, testar **onde** o
sinal detectável de ataque vive.

## Pergunta e hipótese (falsificável)

**H-resíduo:** o sinal detectável de ataque vive no **resíduo off-manifold**
`r = x − x̂`, não nos latents `z` do SAE.

Motivação: o SAE é treinado **clean-only**, então a reconstrução `x̂` é uma
projeção sobre o manifold limpo e `r = x − x̂` é, por construção, o componente
que o dicionário limpo não explica (off-manifold). Perturbação adversarial é
off-manifold → esperamos que o sinal se concentre em `r`.

## Design

### Representações (por amostra, após mean-pool sobre tokens — igual ao treino do SAE)

| Símbolo | Definição | Dim | Papel |
|---|---|---|---|
| `x`     | ativação bruta pooled            | 768  | teto (contém tudo) |
| `z`     | latents `ReLU(enc(x))`           | 1024 | o que o projeto sempre usou |
| `x̂`     | reconstrução `dec(z)`            | 768  | componente on-manifold (limpo) |
| `r`     | resíduo `x − x̂`                  | 768  | componente off-manifold |
| `‖r‖₂`  | norma L2 do resíduo              | 1    | **controle de magnitude pura** |
| `‖x̂‖₂`, `‖z‖₁` | (secundários)             | 1    | controles escalares adicionais |

A linha `‖r‖₂` é o teste decisivo: como o SAE é clean-only, adversarial
reconstrói pior **por construção** → o resíduo é mecanicamente maior. Se
`AUC(‖r‖₂) ≈ AUC(r)`, a detecção é **off-manifold magnitude pura** (a leitura
"detector de magnitude" do resultado negativo).

### Camadas (6)

| Camada | Upstream (artefatos no disco) | FVE | AUC(z) histórico |
|---|---|---|---|
| mlp_0  | `2026-05-28_fgsm-layersweep/.../activations_mlp0` | 0.752 | 0.680 |
| mlp_3  | `…/activations_mlp3`  | 0.788 | 0.720 |
| mlp_6  | `…/activations_mlp6`  | 0.720 | 0.717 |
| mlp_9  | `…/activations_mlp9`  | 0.698 | 0.671 |
| mlp_10 | `2026-05-28_fgsm-multiseed-mlp11/.../activations_seed42` | 0.937 | 0.649 |
| mlp_11 | `…/activations_mlp11` | 0.948 | 0.547 |

Cobrem FVE de 0.70 a 0.95. O resultado-alvo não é um ponto, é a **lei
cross-camada**: `AUC(r)` cresce conforme FVE cai?

> Nota: mlp_10 é a camada canônica de fato do projeto (bug do "first key" em
> `train_sae.py:59-65` — ver CLUSTER_NOTES 2026-06-22). Todas as 6 usam head de
> maio (`outputs/checkpoints/vit_b16_cifar10.pt`, val_acc 0.952) e seed 42.

### Tarefas binárias

1. **clean vs fgsm** (principal)
2. **clean vs stego** (liga ao D5.b)
3. **clean vs benigno matched-L2** × 4 famílias (**extensão** — ver abaixo)

## Metodologia (idêntica entre as representações — comparação pareada)

- Pool sobre tokens: **mean** (consistente com o SAE).
- SAE **congelado**: carregado de `sae.pt` de cada camada; **não re-treinado**.
  Benignos/fgsm/stego são apenas novas entradas passadas pelo encoder/decoder.
- Split: estratificado **70/30**, seed de split fixa, **mesmos índices** pras
  representações (pareado).
- Pré-proc: `StandardScaler` ajustado no treino (z-score) — obrigatório porque
  `x` e `r` têm escalas diferentes.
- Detector: **regressão logística** (espelha o default do projeto).
- Métrica: **ROC-AUC + PR-AUC** no held-out.

## Extensão benigna (matched-L2)

As ativações no disco (layersweep/multiseed) só têm `clean/fgsm/stego` — sem
benignos. Para a tarefa 3, **gerar ativações benignas** matched-L2 nas 6 camadas:

- Reusa os CLIs existentes (`generate_attacks` + `collect_activations`) e os 4
  configs `config/attack/benign_{gaussian_blur,gaussian_noise,jpeg_compression,random_dropout}.yaml`
  (calibrados a L2 ≈ 20.5).
- **Mesmo head (maio) e seed (42)** do layersweep, pra ser apples-to-apples.
- 1 forward pass hookando as 6 camadas de uma vez → ativações benignas de todas
  as camadas num job só. **Job GPU curto** (< 4 GPU-h; sbatch mostrado antes de
  submeter). Os `sae.pt` continuam congelados — benignos só são encodados por eles.

## Padrões previstos

- **H-resíduo confirmada:** `AUC(r) ≈ AUC(x) ≫ AUC(z) ≈ AUC(x̂)`; `AUC(r)` sobe
  quando FVE cai; `AUC(‖r‖₂) ≈ AUC(r)`.
- **Null (sinal nos latents):** `AUC(z) ≥ AUC(r)` — H-resíduo cai.

## Artefatos de saída

- `outputs/decomposition_metrics.csv` — camada × representação × tarefa × {roc_auc, pr_auc}
- `outputs/auc_vs_fve.png` — lei cross-camada (AUC por representação vs FVE)
- `logs/` — log estruturado da análise

## Código

- **Nenhuma edição de código-fonte** (guardrail 2). Adiciona-se 1 script novo
  auto-contido (`scripts/residual_decomposition.py` no source repo, ou local ao
  experimento) que importa `adv_interp.sae.autoencoder.SparseAutoencoder` e lê os
  outputs upstream. Os CLIs `train_detector`/`evaluate_detector` não servem aqui
  (só lidam com dirs de latents, não com `r`/`‖r‖`).

## Caveat de escopo

Confirmar H-resíduo provavelmente **reforça** o resultado negativo (sinal =
off-manifold genérico, não feature introspectiva). A leitura disso para H1/H2 é
conversa do Breno com os orientadores (guardrail 4) — este experimento entrega
números e plot, não interpretação.

## Reprodutibilidade

- `source_repo_sha` em `.experiment-meta.json` (tree limpa).
- Análise é CPU pura sobre artefatos congelados; a extensão benigna é o único
  passo GPU e fica registrada em `submitted_jobs` quando rodar.

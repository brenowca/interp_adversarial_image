# D3.b — Pacote de resultados pros orientadores

**Data**: 2026-06-01
**Gate de decisão**: ~15/jun/2026 (~14 dias)
**Source repo SHA no momento do snapshot**: `fb01809`

> Documento factual — sem interpretação ou recomendação de leitura. Os números
> e suas comparações controladas estão aqui; a decisão D3.b (declarar H1∧H2
> game over ou reabrir alguma hipótese) é a conversa orientadores → Breno.

---

## 1. O que foi pré-registrado (frozen)

Da `PLAN.md` (Fase 2 e 3) e `research-overview.md`:

**H1 — magnitude invariance**
Se o detector aprende estrutura adversarial (não magnitude), AUC deve ser invariante a ε.

Gate: `|Pearson r(ε, AUC)| < 0.3 ∧ var(AUC) < 10⁻³ ∧ mean(AUC) > 0.95 em ε ≤ 0.012`.

**H2 — adversarial specificity**
Detector deve distinguir adversarial de perturbações benignas com mesma norma L2.

Gate: `gap AUC(FGSM) − max AUC(benignos matched-L2) > 0.3 ∧ max benigno < 0.7`.

**Status saindo das Fases 0-3** (frozen, antes de D3.b):

- H1: ❌ **falsificada** — Spearman ρ(ε, AUC) = +0.98 (detector se comporta como magnitude detector).
- H2: ❌ **falsificada pelo gate** — gap = 0.12 pp.

**Critério da decisão D3.b**: investigar 5 variantes pré-listadas antes de declarar game over. Resultado negativo é publicável (paper unificado com D5.b stego).

---

## 2. Os 5 experimentos D3.b — visão tabular

| # | Slug | Commit SHA | Pergunta | AUC (resultado) | Notes |
|---|---|---|---|---|---|
| 1 | `2026-05-28_fgsm-multiseed-mlp11` | `170fada` | Variância do resultado das Fases 0-3 entre 5 seeds | mean=0.6494 std=0.0170 var=2.9e-4 | ViT-B/16, mlp_10+11, ε=0.012 |
| 2 | `2026-05-28_fgsm-layersweep` | `8403e04` | Localização da camada muda H1/H2? | mlp_0=0.680, mlp_3=0.720, mlp_6=0.717, mlp_9=0.671, **mlp_11=0.547** | Só mlp_11 passou SAE health gates |
| 3 | `2026-05-28_mlp-detector-mlp11` | `302363d` | Capacidade do detector é o gargalo? | 0.6845 (vs linear baseline 0.5468, **Δ=+0.1377**) | Mesmas latents mlp_11 |
| 4 | `2026-06-01_fgsm-vit-l-multiseed` | `d7dd227` | Escala do modelo muda H1/H2? | mean=0.4905 std=0.0043 var=1.9e-5 | ViT-L/16, mlp_22+23, idêntico protocolo de #1 |
| 5 | `2026-06-01_sae-topk-mlp11` | `0feccb9` | Parametrização do SAE é o gargalo? | 0.5990 (vs vanilla 0.5468, **Δ=+0.0522**) | TopK k=128 sparsity-matched contra L1 vanilla |

---

## 3. Comparações "controladas" (variável única isolada)

Estes pares fixam tudo exceto a variável estudada — qualquer Δ é atribuível à variável.

### 3.1. Detector linear vs MLP
Mesmas latents do SAE vanilla mlp_11, seed=42, ε=0.012. Isola **capacidade do detector**.

| Detector | AUC | PR-AUC | Δ |
|---|---|---|---|
| Linear (logistic) | 0.5468 | 0.797 | — |
| MLP (hidden=256) | **0.6845** | **0.894** | **+0.1377** |

### 3.2. SAE vanilla vs TopK
Mesmas ativações upstream mlp_11, mesmo detector logistic. Isola **parametrização do SAE**.

| SAE | AUC | FVE | L0 | dead | health |
|---|---|---|---|---|---|
| Vanilla (L1, coef=0.1) | 0.5468 | 0.948 | 118.3 | 28.2% | ✓ |
| **TopK k=128** | **0.5990** | **0.957** | 128.0 | **45.8%** | ❌ dead |

### 3.3. ViT-B/16 vs ViT-L/16
Mesmo protocolo: 5 seeds, ε=0.012, batch_size×MAX_BATCHES = 1600 imgs/seed/type. Isola **escala do modelo**.

| Modelo | AUC mean | AUC std | AUC var | FVE | L0 | dead | health |
|---|---|---|---|---|---|---|---|
| ViT-B/16 (mlp_10+11) | 0.6494 | 0.0170 | 2.9e-4 | 0.937 | 129.5 | 3.3% | ✓ |
| ViT-L/16 (mlp_22+23) | **0.4905** | **0.0043** | 1.9e-5 | 0.994 | 145 | 25-28% | ✓ |
| Δ | **−0.1589** | 3× tighter | | | | | |

### 3.4. Sweep camadas (ViT-B/16, seed=42, single layer)
Variável: **camada onde o SAE/detector vive**.

| Layer | AUC | FVE | L0 | dead | health |
|---|---|---|---|---|---|
| mlp_0 | 0.680 | 0.752 | 106.5 | 38.3% | ❌ |
| mlp_3 | 0.720 | 0.788 | 207.5 | 1.3% | ❌ |
| mlp_6 | 0.717 | 0.720 | 261.9 | 0.1% | ❌ |
| mlp_9 | 0.671 | 0.698 | 161.9 | 3.0% | ❌ |
| **mlp_11** | **0.547** | 0.948 | 118.3 | 28.2% | **✓ (única)** |

---

## 4. Caminhos pros artefatos raw

Todos sob `~/repos/interp_adversarial_image/experiments/` (relativos a este arquivo: `./experiments/`).

```
2026-05-28_fgsm-multiseed-mlp11/outputs/runs/eval_seed{42,43,44,45,46}/metrics.json
2026-05-28_fgsm-layersweep/outputs/runs/eval_mlp{0,3,6,9,11}/metrics.json
2026-05-28_mlp-detector-mlp11/outputs/runs/eval_mlp/metrics.json
2026-06-01_fgsm-vit-l-multiseed/outputs/runs/eval_seed{42,43,44,45,46}/metrics.json
2026-06-01_sae-topk-mlp11/outputs/runs/eval_topk/metrics.json
```

Cada experimento tem também:
- `README.md` — hipótese pré-registrada, setup, tabela de resultados, notas.
- `.experiment-meta.json` — SHAs, jobids, comparisons explícitas, SAE health flags, paths upstream.
- `sbatch/*.sh` — script SLURM que rodou.
- `logs/*.{out,err}` — heartbeats sbatch + stdout/stderr das CLIs.

---

## 5. Caveats metodológicos (do log de execução)

### 5.1. Armadilha do `MAX_BATCHES` (v1 do ViT-L)
O primeiro submit do ViT-L (job `791360`) rodou em 4 min wall mas viu **1/4 do dataset** porque o override `batch_size: 32→8` (margem de segurança pra VRAM do 4070/2080 Ti) não foi compensado escalando `MAX_BATCHES`. v1 AUC mean = 0.4978; v2 corrigido AUC mean = 0.4905. Números próximos, mas **v1 não é comparável ao baseline ViT-B/16** (1600 imgs/seed/type). **v2 (job 791377, MAX_BATCHES=200) é o canonical** — é o que está nas tabelas acima.

Registrado em `experiments/2026-06-01_fgsm-vit-l-multiseed/.experiment-meta.json::submitted_jobs[v1].asymmetry_note`.

### 5.2. TopK dead features
k=128 produz exato L0=128 (estrutural), mas ~46% do dicionário (latent_dim=1024) fica permanentemente dead — o operador top-k nunca seleciona essas features em nenhuma amostra. **SAE health gate `dead < 30%` falhou**. Vanilla (L1 penalty) mantinha 28.2% — passa. Possíveis ajustes não testados: reduzir latent_dim, aumentar k, ou usar TopK auxiliar (Gao et al. 2024 propõe "ghost grads" pra revivir dead features).

### 5.3. Layer sweep — só mlp_11 passa SAE health
Camadas iniciais (mlp_0/3/6/9) falham FVE<0.9 com a config vanilla padrão. Não fizemos sweep de hyperparâmetros do SAE por camada — o gate D3.b não exigia. Isso significa que comparar AUC entre camadas é ruidoso pelo lado do SAE; só mlp_11 produziu um SAE methodologicamente válido.

### 5.4. JumpReLU não rodado
Parking lot dizia `SAE TopK / JumpReLU`. Interpretei "/" como alternativa e rodei só TopK. JumpReLU exige Straight-Through Estimator + threshold aprendível por feature (Rajamanoharan et al. GDM 2024) — implementação mais complexa que TopK. Adiado; pode revisitar se a conversa exigir.

---

## 6. Estado dos repos no momento do snapshot

- `~/repos/interp_adversarial_image/`: clean, **12 commits ahead of remote** (todos os experiments + features dos modelos/SAE — listados em `CLUSTER_NOTES.md` na ordem).
- `~/repos/research-skills-claude/`: clean, **5 commits ahead** (active-experiments archive + convention update).
- Disco artefatos D3.b: ~150 GB on-disk (a maior parte gitignored conforme `.gitignore` do repo).

Push pendente em ambos — guardrail do agente é não pushar; quando você quiser:
```bash
git -C ~/repos/interp_adversarial_image push
git -C ~/repos/research-skills-claude push
```

---

## 7. O que NÃO está aqui (intencional)

- **Interpretação** do que esses números significam pra H1 ou H2 — conversa sua com os orientadores, per o guardrail.
- **Recomendação de próximos passos** (se o paper segue D5.b, se rodar JumpReLU, etc).
- **Análise estatística** além de mean/std/var (qualquer teste de hipótese precisa de input dos orientadores sobre framework).
- **Plots / figuras** — só números nesta primeira passada. Posso gerar plots dos artefatos raw se útil.

Quaisquer dessas posso preparar — me sinaliza.

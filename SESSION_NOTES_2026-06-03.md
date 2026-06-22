# Notas da sessão — 2026-06-03

Resumo detalhado da sessão de trabalho assistida (Claude Code) de 03/jun/2026 no
repo `interp_adversarial_image`. Cobre: o fechamento documental do D3.b, a decisão
do gate, uma série de esclarecimentos metodológicos para a redação da tese, a
descoberta de um trabalho relacionado (SAEgis), estimativas de custo, e operações
de disco/rsync. Documento de referência — não substitui `PLAN.md` /
`RESEARCH_LOG.md` / `D3b_RESULTS.md`, aponta para eles.

---

## 1. Documentação fechada hoje

### `CLUSTER_NOTES.md` — entrada `## 2026-06-03` (commit `0070e73`)
Reorganizada para focar nos **experimentos e perguntas de pesquisa**, não em SHAs:
- **Push resolvido**: `origin/main == HEAD` (`057b015`), branch limpa, tudo pushado
  (inclusive os dois commits que faltavam na lista antiga: snapshot `D3b_RESULTS.md`
  + tracking).
- Os 5 variantes D3.b listados por pergunta + resultado headline (ver §3).
- Pendências humanas marcadas para a conversa com orientadores.

### `RESEARCH_LOG.md` — entrada `## 2026-06-03` (commit `44f7bc8`)
Destravada porque agora **existe veredito** (decisão tomada com orientadores, não
inferência do agente — guardrail respeitado). Registra o fechamento do gate (§2).

> Convenção do repo: `RESEARCH_LOG` é narrativa/interpretação; `D3b_RESULTS.md` é
> factual; `CLUSTER_NOTES` é operacional; `experiments/<slug>/` é fato por-run.
> O log estava "atrasado" de propósito — só recebe entrada quando há leitura a
> registrar.

---

## 2. Decisão do gate D3.b (com orientadores)

**Veredito: H1 ∧ H2 não reabrem.** Nenhum dos 5 variantes resgata as hipóteses
originais. Consolidação como **resultado negativo, unificado com D5.b (stego)** num
único paper de detecção negativa — desfecho pré-registrado como publicável.

**Nova direção decidida:** caracterizar a **distribuição dos dados adversariais vs.
dados de treinamento** no espaço de ativações/latents. Objetivo: dar conteúdo
positivo ao paper negativo — se a detecção é essencialmente "está fora do manifold
limpo", mostrar isso geometricamente explica por que adversarial e benigno
L2-casado ficam tão próximos. Desenho concreto (métricas, camadas) fica para a
próxima rodada de planejamento.

---

## 3. Os 5 variantes D3.b (recapitulação factual)

Detalhe completo em `D3b_RESULTS.md`; raw em
`experiments/<slug>/outputs/runs/eval_*/metrics.json`.

| # | Slug | Pergunta | Resultado | SAE health |
|---|---|---|---|---|
| 1 | `2026-05-28_fgsm-multiseed-mlp11` | variância (5 seeds) | AUC 0.6494 ± 0.0170 (var 2.9e-4) | 5/5 ✓ |
| 2 | `2026-05-28_fgsm-layersweep` | qual camada? | [0.547–0.720], **só mlp_11 health-OK** | 1/5 ✓ |
| 3 | `2026-05-28_mlp-detector-mlp11` | capacidade do detector? | 0.6845 vs 0.5468 linear (Δ+0.14) | — |
| 4 | `2026-06-01_fgsm-vit-l-multiseed` | escala (ViT-L)? | 0.4905 ± 0.0043 (Δ−0.16 vs ViT-B) | 5/5 ✓ |
| 5 | `2026-06-01_sae-topk-mlp11` | parametrização do SAE? | 0.5990 (Δ+0.05), **health falha** (dead 45.8%) | ✗ |

Baseline herdado das Fases 0-3 (frozen): H1 falsificada (Spearman ρ(ε,AUC)=+0.98),
H2 falsificada (gap 0.12 < gate 0.3).

---

## 4. Esclarecimentos metodológicos (para a redação da tese)

### 4.1. Sinal adversarial-específico no regime controlado
- Operacionalizado como o **gap da H2** = `AUC(FGSM) − max AUC(benigno matched-L2)`.
- Medido (Fase 3, `detector_fase1_v2`, ε=0.012 / L2≈20.5): FGSM **0.799** vs melhor
  benigno (gaussian_blur) **0.683** → **gap ≈ 0.12 AUC**.
- **Não vai a zero**: piso off-manifold genérico fica em **0.62–0.68**; o específico
  adversarial adiciona só ~0.12 — ~40% do limiar pré-registrado (0.3).
- ⚠️ Esse gap foi medido na config FGSM=0.80 (Fase 3). O "~0.65 regime controlado"
  é outra config (multiseed mlp_10+11) e **não tem** re-run matched-L2.

### 4.2. Controle matched-L2 (H2) — 4 famílias benignas
Configs calibrados em `config/attack/benign_*.yaml`; anchor FGSM ε=0.012, L2≈20.51
(espaço normalizado, por imagem; ±20%).

| Família | Mecanismo | Param | L2 alvo | L2 medido | AUC |
|---|---|---|---|---|---|
| gaussian_blur | low-pass | `k=11, σ=3.0` | ≈20.8 | 20.49 | **0.683** (max) |
| random_dropout | corrupção esparsa (~75/150k px) | `p=0.0005` | ≈20.5 | 19.97 | 0.679 |
| jpeg_compression | artefato DCT | `quality=30` | ≈20.9 | 20.90 | 0.656 |
| gaussian_noise | ruído aditivo i.i.d. | `σ=0.01` | ≈20.5 | **17.08** | 0.623 |

⚠️ `gaussian_noise` errou o alvo de L2 (17.08, −16.7%) — é o pior-casado e o de
menor AUC. Vale ter os L2 medidos por imagem na tabela final.

### 4.3. Métricas de SAE health (`train_sae.py:236-281`)
Pré-requisito de validade do instrumento (Fase 1 T1.3). Três gates, em tensão entre si:

| Métrica | Fórmula | Gate | Canônico (Fase 1 v2) |
|---|---|---|---|
| **FVE** | `1 − recon_mse / var(x)` | `> 0.9` (prático) | 0.939 |
| **L0** | `mean(#{ \|z\| > 1e-6 })` | `< 0.2 × latent_dim` (204.8) | 140.2 |
| **dead** | frac. de features nunca ativas | `< 0.30` | 0.041 |

`latent_dim=1024`, `sparsity_coeff=0.1` (calibrado por mini-sweep; 0.001 dava
L0≈364 e falhava o gate). Nota: no `PLAN.md` o FVE é formalmente "complementar";
na prática `FVE>0.9` virou o critério de reconstrução nos write-ups do D3.b.

### 4.4. Sweep de camadas — sinal varia, mas confundido pela validade do SAE
AUC bruta varia (0.547–0.720, não-monotônica), **mas a variação é confundida**: as
camadas de maior AUC (mlp_3/mlp_6 ~0.72) têm SAE **inválido** (FVE 0.72–0.79, L0 até
262); a única health-OK (mlp_11) tem a **menor** AUC (0.547, ~random). Conclusão:
**não dá para isolar onde o sinal vive** — sem tuning de SAE por camada, é
inconclusivo por confound. Possível vazamento de magnitude via reconstrução pobre
nas camadas inválidas (não verificado).

| Layer | AUC | FVE | L0 | dead | válido? |
|---|---|---|---|---|---|
| mlp_0 | 0.680 | 0.752 | 106.5 | 38.3% | ✗ |
| mlp_3 | 0.720 | 0.788 | 207.5 | 1.3% | ✗ |
| mlp_6 | 0.717 | 0.720 | 261.9 | 0.1% | ✗ |
| mlp_9 | 0.671 | 0.698 | 161.9 | 3.0% | ✗ |
| **mlp_11** | **0.547** | 0.948 | 118.3 | 28.2% | **✓** |

### 4.5. Em qual camada H1/H2 foram medidas
**Ambas na combinação mlp_10 + mlp_11** (config default `base.yaml` /
`vit_b16.yaml`: `encoder_layer_10.mlp` + `encoder_layer_11.mlp`). Detector lê
latents concatenadas das duas. H1 e H2 são internamente consistentes entre si.
**Não** é mlp_11 single-layer (esse é o 0.547 do sweep — instrumento diferente).

⚠️ **Inconsistência a reconciliar**: FGSM ε=0.012 dá **0.799** (Fase 3) vs **0.649**
(multiseed D3.b) na *mesma* config mlp_10+11. O gap da H2 está ancorado no 0.799.
Precisa decidir qual é o FGSM canônico da tese antes de fixar o número.

---

## 5. Estado dos artefatos no disco
- **D3.b (committado)**: `experiments/<slug>/outputs/runs/` — `eval_*/metrics.json`
  (AUC) e `sae_*/sae/sae_health.json` (health) versionados; tensores pesados
  (`attacks_*`, `activations_*`, `latents/`) gitignored.
- **Fases 2/3 (H1/H2) — SUMIRAM do disco**: `outputs/magnitude_sweep_v2/` e
  `outputs/cross_validation_*/` não existem mais (gitignored, abr/2026). Sobrevive
  só o probe `outputs/checkpoints/vit_b16_cifar10.pt` e remanescentes de smoke.
  **Os números de H1/H2 existem apenas transcritos no `RESEARCH_LOG.md`.**
- → Se H1/H2 vão pra tese, **regenerar** a curva de ε e a tabela matched-L2 na
  config mlp_10+11 (e de quebra reconciliar 0.80-vs-0.65). Breno tem cópias em
  outro PC e está fazendo rsync (ver §8).

---

## 6. Trabalho relacionado descoberto: SAEgis

**"Sparse Autoencoders as Plug-and-Play Firewalls for Adversarial Attack Detection
in VLMs"** — Wang et al. (Magellan/Waseda), arXiv **2605.07447** (mai/2026).
Repo: https://github.com/conan1024hao/SAEgis

| Eixo | SAEgis | Nosso trabalho |
|---|---|---|
| Ideia central | SAE detecta adversarial | **igual** |
| SAE clean-only | sim | **igual** |
| Detector | threshold em feature-firing | linear/MLP sobre latents |
| Modelo | Qwen2.5-VL-3B (VLM) | ViT-B/16 + linear probe |
| Dados | NIPS17 / LLaVA / Medical | CIFAR-10 |
| Ataques | SSA-CWA, M-Attack, FOA (transfer fortes) | FGSM-L∞ sweep de ε, PGD |
| **ε reportado** | **não** | **eixo central (H1)** |
| **Controle benigno matched-norm** | **não tem** | **eixo central (H2)** |
| Resultado | F1 94–100% (positivo) | AUC ~0.65 (negativo) |

**Leitura-chave:** SAEgis **não nos fura** — ele faz o claim positivo **sem os dois
controles** que definem nossa contribuição. Opera em alta magnitude (regime onde
nosso detector também acerta ~0.86) e sem controle benigno (não descarta ser um
change detector — exatamente o que falsificamos como interpretação). Nosso resultado
negativo **explica e questiona** o ~99% deles. Posicionamento: somos o contraponto
controlado/cético. Entra no Related Work; confirmar detalhes no PDF antes de citar.

---

## 7. Estimativa de custo — replicar o regime SAEgis (para comparação)
Premissas: RTX 4090 (PCAD), walltime 24h/job. Gargalo = geração de adversariais
(ataques transfer iterativos, alta incerteza de reprodução).

| Cenário | GPU-h |
|---|---|
| Replicar SAEgis 1× (sem controles) | **~20–90** (dominado por geração de ataque) |
| Comparação **com** nossos controles (ε sweep + matched-norm) | **~60–300+** |

Contexto: todo o D3.b somou ~15–20 GPU-h; cada peça >4 GPU-h precisou de confirmação
(guardrail 3). Só a replicação já excede todo o D3.b. **É decisão de escopo de tese
(orientadores), não experimento incremental.** A pergunta real é "qual é a tese do
paper", não "escalar sim/não". Conflita com a direção decidida (análise de
distribuição), que é mais barata e mais interpretável.

---

## 8. Operacional — disco e rsync
- **Disco `/home` (NFS, destino do rsync)**: 73 TB total, 35 TB usado, **39 TB
  livres**, sem quota por-usuário. Compartilhado entre todos os usuários.
- **Pegada deste repo**: `experiments/` = 119 GB, `outputs/` = 15 GB (~134 GB).
  Candidatos a faxina = `latents/`/`activations_*/`/`attacks_*/` (gitignored,
  regeneráveis).
- **rsync das Fases 2/3** (do outro PC): puxar só o esqueleto leve — `--exclude`
  de `activations_*/`, `attacks_*/`, `latents/**/batch_*.pt`. Para análise de
  distribuição, manter `latents/**/latents_all.pt` (drop os per-batch redundantes).
- **Erro rsync code 23**: "alguns arquivos/atributos não transferidos" — causa nº 1
  é `-a` preservando owner/group entre máquinas diferentes (dados vão, atributos
  falham). Fix: trocar `-a` por `-rlt --no-o --no-g` e capturar `2> rsync-errors.log`
  para ver o motivo real (as linhas acima do resumo).

---

## 9. Pendências em aberto
- [ ] **Reconciliar FGSM 0.80 (Fase 3) vs 0.65 (multiseed)** na config mlp_10+11 —
  decidir o número canônico da tese antes de travar o gap da H2.
- [ ] **Regenerar** curva de ε (H1) e tabela matched-L2 (H2) para ter artefatos
  reproduzíveis de volta (sumiram do disco). Custo baixo, cabe no orçamento.
- [ ] Concluir rsync das Fases 2/3 do outro PC (debugar code 23 se persistir).
- [ ] **Decisão de escopo (orientadores)**: estender análise ao regime VLM/SAEgis?
  (~60–300+ GPU-h) vs seguir a direção decidida (análise de distribuição).
- [ ] Medir L2 real por imagem das 4 famílias benignas (fechar o flanco do
  gaussian_noise) antes da redação.
- [ ] Adicionar SAEgis ao `RELATED_WORK.md` com posicionamento.
- [ ] `git push` dos commits de hoje (`0070e73`, `44f7bc8`) — prerrogativa do Breno.

---

## 10. Commits desta sessão (locais, não pushados)
- `0070e73` docs(CLUSTER_NOTES): 2026-06-03 D3.b wrap-up entry
- `44f7bc8` docs(RESEARCH_LOG): 2026-06-03 D3.b gate verdict + new direction

(identidade git setada via `-c` por commit — o nó estava sem `user.name/email`
configurados.)

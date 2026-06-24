# Research Log

Registro cronológico de avanços, achados e interpretações. Separado de `PLAN.md` (prescritivo, evolui por fase) e de `DESIGN_CHOICES.md` (decisões pontuais com rationale). Este log existe para preservar a **narrativa** do projeto: o que aprendemos, quando, e o que mudou de leitura.

Convenção: entradas em ordem cronológica inversa (mais recente no topo). Datas em ISO. Cada entrada é auto-contida — o leitor não precisa rolar até o final pra entender o contexto.

---

## 2026-06-24 — Recalibração metodológica + re-run corrigido + crítica adversarial

### O que aconteceu

Investigação do gap "FGSM 0.80 (Fase 3) vs 0.65 (D3.b)" expôs que o **protocolo de
detecção** canônico era defeituoso: **in-sample** (treina e avalia no mesmo
conjunto), **pooled** (clean vs {fgsm,stego} juntos), **sem padronização**,
detector **sub-otimizado**, e em parte no **head de abril** (sobrescrito). Além
disso a AUC canônica era da **camada 10** (bug "first-key" em `train_sae`), não
mlp_11/10+11 como os docs diziam.

**Rewire (commits `f396f62`…`871e4df`):** fonte única `detection/evaluation.py`
(grouped-CV por imagem-fonte, padronizado, logística convergida), `evaluate_detector`
per-família, `train_sae`/`encode_latents` com `--target-layer` honesto,
`cross_validation.sh` com gate H2 isolado + **medição de L2 + guard de alinhamento**.
CLIs validados; números antigos reprodutíveis no SHA anterior.

### Re-run corrigido (job 797211, head de maio, layer_10)

- **H1:** AUC(ε) sobe 0.67→1.0 e **satura** em ε≥0.012. Gate falha nos 3 critérios.
- **H2:** fgsm 0.9999; benignos 0.85–0.94; **gap 0.06**; gate falha. ⚠️ matched-L2
  **não medido** neste run (corrigido no código; v2 emite).

### Crítica adversarial (3 agentes: 1 auditoria + 2 críticos científicos)

Convergência forte, **registrada como material para os orientadores** (não decide
narrativa, não relaxa gates — guardrail 4). Detalhe em **`CRITIQUE_2026-06-24.md`**.
Pontos principais:

1. **O SAE não é load-bearing para a detecção.** A ativação **crua** `x` (sem SAE)
   dá AUC=1.0 em **todas** as camadas, incluindo **mlp_0** — `z` (latents) ≈ 1.0,
   às vezes menor. "via SAEs" e "introspecção" não são sustentados pela detecção; o
   `PLAN.md`/`RELATED_WORK.md` pré-registraram exatamente esse teste de falsificação.
2. **Drift pergunta↔resposta:** "o modelo sabe que está sob ataque?" nunca foi
   operacionalizado; mede-se separabilidade de distribuições (trivial off-manifold).
3. **Saturação** torna os gates não-informativos; o regime discriminante (ε≤0.004)
   não foi usado no H2; "corrigido fortalece o negativo" é ao contrário.
4. **Baselines obrigatórios não rodados:** Mahalanobis raw-activation (Lee 2018),
   PGD, sonda não-linear/não-mean-pooled.

**Reframe proposto (material, não decisão):** paper de métodos + negativo —
"FGSM é linearmente separável de clean já na 1ª camada, igual a benignos L2-casados;
sinal off-manifold de baixo nível; SAE não adiciona sobre ativação crua; sonda
linear+mean-pool não certifica ausência de sinal fino". Decisões de escopo do v2
(ε não-saturado, baseline raw-x, PGD, retirar framing de introspecção) ficam para
a conversa com os orientadores.

---

## 2026-06-03 — Decisão do gate D3.b: paper negativo + aprofundar a distribuição

### Contexto

Os 5 variantes pré-registrados de D3.b foram executados e arquivados entre
2026-05-28 e 2026-06-01 (multi-seed mlp_11, sweep de camadas, detector MLP,
ViT-Large multi-seed, SAE TopK). O pacote factual — perguntas, AUC, SAE health,
comparações controladas e caveats — está em `D3b_RESULTS.md`; raw em
`experiments/<slug>/outputs/runs/*/metrics.json`. Esta entrada registra a
**leitura** que fechou o gate, decidida com os orientadores.

### Veredito: H1 ∧ H2 não reabrem

Nenhum dos variantes resgata as hipóteses originais. O quadro dos 5:

- **Variância** (multi-seed) — o resultado negativo é estável, não ruído:
  AUC 0.6494 ± 0.0170 em ViT-B/16. Não é um seed azarado.
- **Camada** (sweep) — AUC varia [0.547–0.720], mas só `mlp_11` produziu um SAE
  metodologicamente válido (demais falham FVE<0.9). A variação não vira sinal
  introspectivo; é o SAE que muda de qualidade por camada.
- **Capacidade do detector** (MLP) — trocar linear→MLP move AUC (0.5468→0.6845),
  o que indica que o gargalo não era a expressividade do detector e sim o que há
  nas latents pra ser lido.
- **Escala** (ViT-Large) — não melhora; AUC cai pra 0.4905 (−0.159 vs ViT-B).
  Modelo maior não expõe mais estrutura adversarial-específica.
- **Parametrização do SAE** (TopK) — ganho marginal (+0.052) e ainda assim quebra
  o health gate de dead features (45.8%). Não é a parametrização que segura.

Conclusão consistente com o fechamento das Fases 0–3 (entrada 2026-04-24): o
sinal introspectivo via SAE existe mas é pequeno e não atinge o limiar que
justificaria a narrativa original. **Decisão: encerrar a busca por H1∧H2 e
consolidar como resultado negativo, unificado com D5.b (stego)** num único paper
de detecção negativa. Resultado negativo era pré-registrado como publicável —
este é o desfecho previsto, não um abandono.

### Nova direção: caracterizar a distribuição adversarial vs. treino

A leitura "mistura" de 2026-04-24 deixou em aberto **o que** o detector de fato
captura — a hipótese era (a) "há perturbação no manifold das ativações" +
(b) "gradiente-assinado tem estrutura específica", com (a) explicando o sinal
nos benignos L2-casados e (b) o acréscimo até FGSM. O paper negativo precisa
sustentar essa leitura com evidência direta, não só com os gates falhando.

**Decisão: aprofundar a análise para entender melhor a distribuição dos dados
adversariais em relação aos dados de treinamento** — caracterizar onde, no
espaço de ativações/latents, os exemplos adversariais caem em relação à
distribuição limpa (de treino). Isso é o que dá conteúdo positivo ao paper
negativo: se a detecção é essencialmente "está fora do manifold limpo", mostrar
*isso* geometricamente é o resultado, e explica por que adversarial e benigno
L2-casado ficam tão próximos (ambos saem do manifold) e por que o gap residual
é pequeno.

Direção decidida com os orientadores — o desenho concreto (que métricas de
distância/densidade, clean vs adversarial vs benigno, em quais camadas) fica
pra próxima rodada de planejamento.

### Estado consolidado

Pipeline limpo e 4 fases rodadas end-to-end com bugs críticos corrigidos. Artefatos canônicos:

- Classificador: `outputs/checkpoints/vit_b16_cifar10.pt` (linear probe, val_acc 0.9486).
- SAE clean-only: `outputs/runs/sae_fase1_v2/sae/sae.pt` (L0=140, FVE=0.94, dead=4%).
- Detector FGSM: `outputs/runs/detector_fase1_v2/detector.pt` (AUC 0.7993 em FGSM ε=0.012).
- Sweep de ε (pós-fix): `outputs/magnitude_sweep_v2/magnitude_sweep_metrics.csv`.
- Cross-validation H2: `outputs/cross_validation_20260423_201111/cross_eval_report.json`.

### H1 — "detector não é magnitude detector": falsificada

Gates pré-registrados após fix do FGSM:

| Gate | Valor | Status |
|---|---|---|
| \|Pearson r(ε, AUC)\| < 0.3 | +0.920 | ❌ |
| var(AUC) < 10⁻³ | 6.7×10⁻³ | ❌ |
| mean(AUC) > 0.95 | 0.759 | ❌ |

AUC varre 0.65 → 0.86 conforme ε vai de 0.001 a 0.032 (Spearman ρ=+0.98). Padrão de magnitude detector clássico. A versão pré-fix desse sweep dava AUC ~0.88 plana — aparente sucesso da H1 — mas era artefato do bug do clip (ver próxima entrada).

### H2 — "detector é adversarial-específico": falsificada pelo gate; existe gap pequeno

Benignos calibrados para L2 ±20% do FGSM ε=0.012 (target 20.5):

| Distribuição | AUC | L2 |
|---|---|---|
| FGSM ε=0.012 | **0.799** | 20.51 |
| gaussian_blur (k=11, σ=3.0) | 0.683 | 20.49 |
| random_dropout (p=0.0005) | 0.679 | 19.97 |
| jpeg q=30 | 0.656 | 20.90 |
| gaussian_noise σ=0.01 | 0.623 | 17.08 |
| **gap (FGSM − max_benigno)** | **0.116** | — |

Gate pré-registrado: gap > 0.3 **e** max_benign < 0.7. Passa só o segundo (0.683 < 0.7). Gap de 0.12 pp é estatisticamente significativo (SE ~0.015–0.02 com 1600 amostras) mas bem abaixo do threshold.

### Leitura conjunta H1 ∧ H2

Duas leituras fortes que os dados **descartam**:

- **Change detector puro**: previa benignos L2-casados em AUC ≈ 0.80. Observado 0.62–0.68. Refutada.
- **Adversarial detector puro**: previa benignos em AUC ≈ 0.50. Observado 0.62–0.68. Refutada.

Leitura consistente com os dados:

- **Mistura**: o detector captura (a) "há perturbação no manifold das ativações" + (b) "gradiente-assinado tem estrutura específica". (a) responde por 0.62–0.68 nos benignos; (b) pelo acréscimo até 0.80 em FGSM.

Ou seja: a proposta original ("SAE expõe features adversarial-específicas") **não se sustenta no rigor dos gates**, mas também não desaba no nulo trivial "tudo é magnitude". O sinal genuinamente introspectivo existe, é pequeno (~0.12 pp), e não alcança o limiar que justifica a narrativa do título.

### Caveats de escopo (modulam força, não reviram conclusão)

- 1 seed; 1600 amostras/variante; 1 camada (`mlp_11`); 1 arquitetura de SAE (linear + L1); 1 detector (logística); 1 ε de treino (0.012).
- Classificador é linear probe (backbone IN-1k congelado). Invariâncias do pretraining dominam.
- Cenários que **testariam hipóteses adjacentes** (não "salvariam" H1/H2): SAE TopK/JumpReLU; detector não-linear; múltiplos seeds com CI; sweep de camadas.

### Status de publicação

Gate do PLAN.md §"Gate de publicação" exige H1 **e** H2 aprovadas. Nenhuma aprovada. Caminho natural: **paper de resultado negativo + lições metodológicas**, com bug do clip como case-study de pitfall em detecção adversarial baseada em ativação.

---

## 2026-04-23 — Bug crítico do clip (OOD artifact) descoberto ao calibrar Fase 3

### Achado

Durante calibração do ruído benigno para casar L2 com FGSM ε=0.012, medi a L2 do próprio FGSM: **~284 por imagem**, em vez dos ~20 esperados pela aritmética de ε=0.012 em 3×224×224 pixels. Inconsistência gritante.

### Root cause

Em `src/adv_interp/attacks/fgsm.py` (pré-fix):

```python
adv_images = images + epsilon * grad_sign
adv_images = torch.clamp(adv_images, 0.0, 1.0)  # ← errado aqui
```

`images` chegava nesse ponto ImageNet-normalizado, com range real ≈ [−2.12, 2.64]. O clamp para [0, 1] era aplicado no espaço errado:

- Pixels em −2.12 viravam 0.0 (deslocamento ~2.1).
- Pixels em 2.64 viravam 1.0 (deslocamento ~1.6).

A imagem "adversarial" saía do manifold ImageNet-normalizado e ocupava [0, 1] no espaço normalizado — equivalente, em pixel, a uma imagem quase toda cinza-claro. Em termos estatísticos: input esperado tinha mean ≈ 0, std ≈ 1; adversarial pós-clamp tinha mean ≈ 0.5, std ≈ 0.3. Distribuições totalmente diferentes. Isso é o **OOD do clip**: um out-of-distribution artificial gerado pelo clamp no espaço errado, que o detector aprendeu a ler.

Mesmo bug em `pgd.py`.

### Por que isso inflou AUC da versão pré-fix

O detector não estava aprendendo "FGSM vs clean". Estava aprendendo "espremido-para-[0,1]-no-espaço-normalizado vs clean". Dois regimes trivialmente separáveis em qualquer camada intermediária do ViT.

Evidência quantitativa — Δ (AUC_pré-fix − AUC_post-fix) por ε:

| ε | AUC pré-fix | AUC post-fix | Δ |
|---|---|---|---|
| 0.001 | 0.881 | 0.654 | **−0.23** |
| 0.002 | 0.880 | 0.647 | **−0.23** |
| 0.008 | 0.874 | 0.760 | −0.11 |
| 0.012 | 0.876 | 0.801 | −0.08 |
| 0.032 | 0.880 | 0.860 | −0.02 |

Δ decresce com ε — o artefato do clip contribuía ~0.23 em AUC quando a perturbação legítima era invisível (ε=0.001) e apenas ~0.02 quando ela dominava (ε=0.032). Isso explica por que a versão pré-fix do sweep tinha AUC **plana em 0.88** (falsa confirmação de H1): o sinal dominante era o OOD do clip, não ε.

### Fix

Desnormalizar → clipar em [0,1] → renormalizar. Em `src/adv_interp/attacks/fgsm.py` (pós-fix):

```python
x01 = images.detach() * std_t + mean_t
x01_adv = torch.clamp(x01 + epsilon * grad_sign, 0.0, 1.0)
adv_images = (x01_adv - mean_t) / std_t
```

Clipe acontece no espaço onde faz sentido físico (pixel [0,1]); entrada da rede volta ao espaço normalizado. L2 pós-fix em ε=0.012: 20.51, consistente com teoria.

Fix análogo em `pgd.py`. Benignos e stego em `generate_attacks.py` também precisaram de `_renormalize` pós-perturbação pelo mesmo motivo.

### Lição metodológica

Em detecção adversarial baseada em ativação, **qualquer manipulação de input fora do manifold de pretraining gera OOD massivo em camadas intermediárias**. Antes de reportar AUC, medir L2 da perturbação e comparar com teoria. Sanity check barato que mataria este bug em minutos.

Pitfall candidato a ir no paper como case study.

### Impacto no plano

- Fase 2 rerodada como "v2". Resultado honesto: H1 falsificada.
- Fase 1 rerodada como "v2". AUC caiu 0.881 → 0.799 (o leakage da F0 e o OOD do clip estavam ambos ativos no número de 0.90 da F0).
- Fase 0 preservada como histórico (sem rerun isolado); o baseline canônico pós-fix é F1v2.
- Bug permitiu reinterpretar todos os resultados anteriores: a "aparente invariância de AUC em ε" era artefato, não evidência de H1.

---

## 2026-04-21 — Pipeline desbloqueado, Fase 0 concluída

### Contexto inicial

Projeto herdado com pipeline quebrado: `collect_activations` salvava apenas labels, logs vazios em múltiplas CLIs, classificador ViT com head aleatória (FGSM gradava sobre ruído). Sem linear probe treinado, não havia ataque adversarial legítimo.

### Decisões-chave tomadas nesta fase

- **Opção A (linear probe)** em vez de full fine-tune. Frozen backbone ViT-B/16 IN-1k + head `nn.Linear(768, 10)` treinada em CIFAR-10. Rationale: adversarial *sobre features de um modelo pretrained estável* é o regime interpretável; full fine-tune contaminaria as features. Ver DESIGN_CHOICES D1.
- **ImageNet normalization end-to-end**. Removido bloco `normalize:` de `config/data/cifar10.yaml` (que tinha stats CIFAR). Backbone foi treinado com stats IN-1k; manter consistência simplifica debugging.
- **Batch size 32, num_workers 4** em `config/base.yaml`. Motivo: FGSM precisa de backward sobre input, dobra memória vs forward-only. Batch 128 estourou 6GB na GTX 1060.

### Resultados

- Linear probe: val_acc 0.9486 em 1 epoch, batch 96, AMP fp16, ~43 min. 3 épocas era overkill.
- Pipeline ponta-a-ponta: `roc_auc = 0.8979`, mas com SAE treinado em mix `{clean, fgsm, stego}` — número não-interpretável, serviu só como smoke test.

### Lições

- Smoke test de pipeline **não é** smoke test de metodologia. AUC 0.90 da Fase 0 foi otimisticamente lido como "boas notícias" e só a Fase 1 revelou que ~1.7 pp vinham de leakage direto — e o bug do clip só foi flagrado na Fase 3. Em retrospecto, sanity checks baratos (medir L2 da perturbação, auditar fontes do treino do SAE) deveriam estar no smoke test, não só no gate final.

---

## 2026-04-20 — Início do projeto

Análise inicial da proposta e montagem do PLAN.md com 4 fases e gates pré-registrados. Consulta à literatura (RELATED_WORK.md) posicionou o método em relação a Xu et al. (Feature Squeezing), Carlini & Wagner, Bricken et al. (SAE interpretability), entre outros. Proposta original: "SAE treinado em clean-only expõe features adversarial-específicas cuja detecção (i) é independente de ε [H1] e (ii) se mantém específica a adversariais vs benignos L2-casados [H2]".

Decisão metodológica fundamental: **gates pré-registrados** para H1 e H2, com anti-condições explícitas e proibição de relaxamento pós-facto. Essa disciplina foi o que permitiu, meses depois, ler honestamente o resultado negativo em vez de narrar sucesso.

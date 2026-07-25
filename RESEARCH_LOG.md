# Research Log

Registro cronológico de avanços, achados e interpretações. Separado de `PLAN.md` (prescritivo, evolui por fase) e de `DESIGN_CHOICES.md` (decisões pontuais com rationale). Este log existe para preservar a **narrativa** do projeto: o que aprendemos, quando, e o que mudou de leitura.

Convenção: entradas em ordem cronológica inversa (mais recente no topo). Datas em ISO. Cada entrada é auto-contida — o leitor não precisa rolar até o final pra entender o contexto.

---

## 2026-07-25 — Ataque de deslocamento MÍNIMO: a célula vazia da matriz é ocupável (piso ≈ 0.30 @ mlp_10), mas o detector continua enxergando

A célula vazia do §0 (`EXPERIMENT_PLAN_ATTACKS.md`) — *significado adversarial a
deslocamento de escala benigna* — estava ocupada só por um **candidato**. O E7
(`2026-07-21_cw-attack`) testou o candidato (CW-L2, norma de INPUT mínima) e ele caiu em
‖Δx‖ = 1.811 @ mlp_10, escala do FGSM (2.001), não da benigna (jpeg matched-L2 0.284):
norma de input mínima não compra deslocamento de ativação mínimo. Run
`experiments/2026-07-25_min-displacement-cw/` (SHA 65c4be1; smoke 807618, full 807621
4h41, re-análise 807686) ocupa a célula **por construção**, com atacante NOVO
(`src/adv_interp/attacks/cw_min_displacement.py`, não é o torchattacks.CW): minimiza
‖h_mlp10(x′) − h_mlp10(x)‖² + c·max(margin,−κ), reparam tanh em pixel [0,1], Adam interno
+ busca binária externa em c; pré-registro (piso = UPPER BOUND, ramos 1/2/3, banda benigna
0.30) escrito ANTES do full.

**Resultado (fontes: `outputs/full/{floor_summary,detection_auc,perp_parallel,verdict}.json`):**

- **Piso ‖Δx‖ @ mlp_10 = 0.2980 (mediana), IQR [0.2353, 0.3679], mean 0.3048 ± 0.0926**,
  sobre as 1536 imagens classificadas corretamente no clean — **ASR = 1.0000** nelas.
  50.7% dos pisos ≤ 0.30. Ou seja: existe ataque funcional na escala de deslocamento do
  jpeg matched-L2 (0.2836), 1 ordem abaixo do FGSM@0.004 (2.0011) e 6× abaixo do CW de
  input-L2 (1.8109). **Veredito pré-registrado: ramo 1 — mas por um fio**; a descrição
  honesta é que a distribuição do piso *encavala* a âncora benigna, não fica abaixo dela.
- **Piso é upper bound.** `pareto_trace.csv` mostra a mediana estável em ≈0.307–0.315 de
  c=0.1 até c=0.0125 antes da ASR degradar (busca fundeando, não estourando orçamento),
  mas o run usou 112 passos internos em vez dos ~200 esboçados (realocação por throughput,
  `params.yaml: attack.search_budget_rationale`) — e busca menos convergida só
  SUPERESTIMA piso. Frase segura: "não achamos sucesso abaixo de ≈0.24 sob este ataque".
- **O custo é pago em input, e não é sutil**: L∞ pixel mediana **0.1369** (34× o ε do
  FGSM@0.004), L2 pixel 8.39. São imagens visivelmente perturbadas. É o ponto C-1 do §0
  na forma mais afiada: norma de input e ‖Δx‖ não são só eixos distintos — eles se
  *trocam* um pelo outro.
- **[ADVISOR-PENDENTE] Assimetria a deslocamento casado.** Com ‖Δx‖ praticamente igual
  (0.2980 vs jpeg 0.2836), AUC z = **0.9897** aqui contra **0.6038** do jpeg
  (`2026-06-29_h2-v2-eps0004/outputs/h2_crossval/metrics.json`) — ~0.39 de diferença onde
  a leitura "detectabilidade é função de ‖Δx‖" prevê coincidência. Tem o formato do ramo
  **(b)** pré-declarado do E7 ("‖Δx‖ pequeno E AUC ≥ ~0.8 → estrutura adversarial visível
  além do deslocamento; muda a conclusão do paper, não o critério"). **Reporto, não
  interpreto**: há explicação alternativa viva que este run não exclui — a perturbação de
  input é enorme comparada à do jpeg, então o deslocamento, pequeno em norma, pode apenas
  apontar para fora da variedade dos dados, e uma sonda linear em 768 dims lê *direção*
  sem ler magnitude. Separar "estrutura adversarial" de "direção OOD induzida pelo input"
  exige um controle que este run não tem (família benigna casada no L∞ do piso, ou o mesmo
  ataque restrito a norma de input tipo-jpeg). Decisão de escopo é do Breno.
- **Eixo mecanismo (E12), consistente e mais afiado**: 92.40% da energia do deslocamento-
  piso é ⊥ ao subespaço funcional no head rep (FGSM: 87.75%), e o sinal do detector mora
  lá — AUC ⊥ 0.9997 ≈ full 0.9996, ∥ sozinho 0.7804. Local no mlp_10 (n=256): 98.66% ⊥ e
  ∥ sozinho **0.5179 (acaso)**. Mesmo num ataque otimizado para mover a ativação o mínimo
  possível, o detector lê a parte do deslocamento que *não* é o ataque.
- Ressalva: `z@mlp_11` usa SAE com `dead_feature_fraction` 0.366 (falha o gate 0.30; FVE
  0.947 passa) — reportado como medido, não relaxado.

**Dois bugs achados pelos próprios sanity checks do run (e corrigidos sem re-rodar o
ataque):** (1) `collect_activations` renumera os batches por índice de enumeração sobre
`sorted(glob)`, então relê-los ordenados **permuta** os blocos assim que há ≥11 arquivos
(`batch_10` < `batch_2`) — o arquivo de ativação `batch_10` continha o bloco `batch_18`
dos records. Um smoke de 3 batches **não pode** pegar isso (permutação = identidade). O
join agora é feito casando vetores de labels bloco a bloco (bijeção verificada); o
cross-check atacante-vs-`compute_displacement` caiu de 0.548 para 6.66e-07. Isso é risco
latente para qualquer join por-exemplo futuro, não só deste experimento. (2) 64 imagens
(= 1 − clean_acc 0.96) já são classificadas errado, então a busca "vence" no passo 0 com
deslocamento **zero**; não são ataques. O floor set agora condiciona em clean-correct, o
que *remove 64 zeros* e move a manchete para **cima** (0.2932 → 0.2980) — direção
conservadora. Duas contagens independentes batem (64 == 64).

---

## 2026-07-23 — Replicação 5-seed do E1 matched-‖Δx‖: **REPLICA** (gap ≤ 0 estável; assimetria estatística fechada)

O resultado-dobradiça do paper (E1, `2026-07-22_h2-matched-dx`: com benignos casados no
‖Δx‖ do FGSM @ mlp_10, o gap de especificidade H2 fica ≤ 0) era single-seed, enquanto o
gap matched-L2 que ele derruba (0.199) tinha 5 seeds + bootstrap
(`2026-07-02_gap-robustness`). Run `experiments/2026-07-23_h2-matched-dx-multiseed/`
(SHA affb818; smoke 806936, full array 806937_[0-4], 5/5 COMPLETED, 24–42 min/seed):
seeds {42..46}, convenção D3.b/gap-robustness (draws + subset de imagens + SAE clean-only
regenerados por seed), calibração REUSADA do seed 42 com verificação `within_tol` ±20%
por família por seed.

**Expectativa pré-registrada no README ANTES de rodar** (barra 0.05 do G5.3, std
populacional, @ mlp_10 ∧ mlp_11): **REPLICA** — confirmada em todas as 4 células do gate
(`outputs/multiseed_summary.csv` / `multiseed_verdict.json`):

- **mlp_10: gap_z = −0.0627 ± 0.0028** (mean+2std −0.0570); gap_x = −0.0128 ± 0.0021
- **mlp_11: gap_z = −0.0760 ± 0.0049** (mean+2std −0.0662); gap_x = −0.0118 ± 0.0010
- Cross-seed std é ~1–2 ordens de grandeza menor que |gap|; nenhuma célula chega perto
  de +0.05 (condição REVERTE: mean−2std > 0.05 — não disparou em nenhuma).
- Sanity 5/5 seeds: `matched_dx_ok` (25/25 células família×seed em ±20% do alvo 1.9941,
  sem recalibração), `clean_alignment_ok`, `labels_align_ok`, ASR FGSM 0.762–0.785,
  FVE mlp_10 0.937–0.939 / mlp_11 0.948–0.949. z de mlp_0/3/6/9 inválido em todos os
  seeds (FVE<0.9, mesmo padrão do E1/E2).
- **Ressalvas reportadas**: (a) `dead_feature_fraction` @ mlp_11 > 0.30 nos seeds 44
  (0.349) e 45 (0.311) — FVE passa; excluindo essas células z o gap_z médio vai a
  −0.0791 (n=3), veredito inalterado; se o bound de dead features também deve invalidar
  z é decisão do Breno/orientadores. (b) Correção de nota do scaffold: `generate_attacks`
  usa train loader shuffle=True seedado → cada seed amostra um subset diferente de
  imagens (replicação mais forte que o assumido; detalhe no README do experimento).

Leitura factual: o resultado E1 não é acidente de seed. Pendências no repo do paper
(NÃO tocado): Table 6 ganha ±std; barra matched-‖Δx‖ de `fig_gap_regimes` ganha error
bar; parágrafo "The decisive run is single-seed" das Limitations reescrever/remover —
tudo lendo `outputs/multiseed_summary.csv` deste experimento.

---

## 2026-07-23 — ‖Δx‖ do jpeg matched-L2 medido: cai na faixa benigna (fecha o caveat da fig_amplification)

Célula de medição que faltava na campanha E1–E12: o smoke da biblioteca
(`2026-07-21_attack-lib-smoke`) mediu ‖Δx‖ @ mlp_10 dos benignos matched-L2 só para
noise/dropout/blur — o jpeg ficou de fora e o paper carrega o caveat "JPEG's displacement
was not measured in this run" na fig_amplification. Run
`experiments/2026-07-23_jpeg-matched-l2-dx/` (job 806927, 2:01 em cidia, reuse puro de
ativações congeladas — nada regenerado; SHA dbd9072).

Expectativa pré-declarada no README ([EXPLORATORY]): jpeg na ordem dos demais benignos
(~0.2–0.6). **Confirmada.** Números de `outputs/displacement_summary.json` (n=1600,
mesma base `acts_mlp10` dos valores do smoke):

- **jpeg @ mlp_10: ‖Δx‖ = 0.284 ± 0.165** — entre dropout (0.215) e blur (0.586), ~7×
  abaixo do FGSM (2.001) com input-L2 idêntico (6.907, ratio 1.008 — reproduzido
  exatamente do `l2_report` do 2026-06-29, rel_err 0.0). Cauda por-imagem até 1.92.
- **stego @ mlp_10: 0.090 ± 0.092** (adição de escopo do Breno, mid-session) — abaixo de
  todos os benignos, consistente com o orçamento de input 3× menor (L2 2.239, NÃO
  matched; controle de perturbação, ASR≈0 — não é ataque).
- Secundário mlp_11: jpeg 0.196 ± 0.126, stego 0.066 ± 0.068. mlp_0/3/6/9 não medidos
  (ativações não existem para essas famílias; hooks eram mlp_10/11).
- Sanity: input-L2 vs l2_report, clean-alignment entre as 3 fontes de ativação e labels
  batch-a-batch — todos OK.

Leitura factual (sem mudança de narrativa): a figura de amplificação ganha o ponto jpeg
na faixa benigna; o caveat sai. Pendência no repo do paper: atualizar
`figs/src/fig_amplification.py` (ler o novo `displacement_summary.json`) e a legenda de
`fig:amplification`.

---

## 2026-07-22 — Campanha EXPERIMENT_PLAN_ATTACKS (E1–E12): fechamento experimental [interpretação advisor-pending]

Execução completa do plano de ataques (rev. 2026-07-21), 10 experimentos obrigatórios,
todos rodados no cluster e commitados. Reeixa a leitura de **input-L2** para
**deslocamento de ativação ‖Δx‖** (o que o detector de fato lê). Biblioteca (unidades
A–F, tests-first, 19/19 verdes; `IMPLEMENTATION_PLAN_ATTACKS.md`) e todos os runs
commitados localmente (push pendente — Breno).

### Resultados por experimento (números lidos dos artefatos citados)

- **E1 — H2 matched-‖Δx‖, 6 camadas** (`2026-07-22_h2-matched-dx`, job 806626). Calibração
  model-in-loop convergiu: alvo FGSM ‖Δx‖=1.994 @ mlp_10; benignos recalibrados a
  1.78–2.005 (todos `within_tol`) — pela 1ª vez benigno e adversarial compartilham o eixo
  ‖Δx‖. Emite `displacement.csv` (por-exemplo, 6 camadas) + `scores.csv` (inputs do E5).
  A ‖Δx‖ casado, o melhor benigno é tão/mais detectável que o FGSM → **sem gap de
  especificidade adversarial** (ver E5). Ressalva: SAE FVE ruim fora de mlp_10 (ver E2).
- **E2 — decomposição 6 camadas @ε=0.004** (`2026-07-21_decomp-6layer`). `gap_x` cresce com
  profundidade: mlp_0 +0.018 → mlp_10 +0.180 (especificidade é late-layer). **SAE FVE
  péssima nas camadas iniciais** (mlp_0/3/6/9 = 0.08–0.35; só mlp_10/11 ~0.80) → os números
  `z` fora de mlp_10 **não são confiáveis** (advisor-pending: config de SAE por camada).
- **E3 — AUC condicionada a sucesso** (`2026-07-21_success-conditioned`, job 806635). Na
  banda com poder: AUC(sucesso)≈AUC(falha) em todo ε — ε=0.002 0.780/0.782, ε=0.004
  0.928/0.939, ε=0.008 0.997/0.999. **A detecção independe de o ataque ter flipado o
  rótulo** → lê deslocamento, não eficácia.
- **E4 — pacote estatístico** (`2026-07-21_stat-package`, job 806588). Null clean-vs-clean
  AUC **0.500±0.018** (chance quando deve); permutação p=0.0099. (Bootstrap do gap `(a)`
  não gravou — pendência.)
- **E5 — figura-título (colapso)** — ver entrada abaixo. Em ‖Δx‖ casado as curvas
  **separam** (family_adds_power, p=0, Δr²=0.373), mas ao longo de eixo de **textura**
  (fgsm 0.877 ≈ gaussian_noise 0.890; blur/jpeg/dropout ≤0.52), **não** adversarialidade.
- **E6 — ‖Δx‖ do PGD** (`2026-07-21_pgd-displacement`). PGD ‖Δx‖ 1.24→3.11 (satura); FGSM
  ε=0.004 (2.00) cai **dentro** da faixa; PGD@0.002 (2.007) ≈ FGSM@0.004 — par matched.
- **E7 — CW-L2** (`2026-07-21_cw-attack`, job 806593). ASR **1.0**, input-L2 4.94 (< FGSM
  6.85, norma mínima) mas ‖Δx‖ **1.81** (≈ FGSM, ≫ benignos) e detecção **0.865** →
  **branch (c) amplificação**: a rede amplifica a direção adversarial de input mínimo num
  deslocamento grande. O cell "ataque bem-sucedido de baixo deslocamento" **fica vazio**.
- **E8 — Mahalanobis-on-x** (`2026-07-21_mahalanobis`). maha-x 0.48–0.68 vs logística
  0.67–0.99 (Δ −0.18 a −0.45): a distância genérica **não** reproduz o probe treinado.
- **E9 — stego token-resolvido** (`2026-07-21_stego-token`, job 806219). meanpool 0.542,
  cls 0.517, maxpool 0.512, **mas best-per-token 0.667** (cluster tokens 1–6, mediana
  0.508). Stego é indetectável **quando mean-poolado**, não em princípio → **L4 rescope**
  ao instrumento pooled (advisor-pending); CW carrega sozinho a âncora de baixo input.
- **E12 — Jacobiano j-space** (`2026-07-21_jacobian`). Projection-ablation (J=W exato,
  n=1600): **auc_full 0.968, auc_⊥ 0.967, auc_∥ 0.694**; **88% da energia de ‖Δx‖ em ⊥**.
  O detector lê o componente off-manifold, é **quase cego à direção funcional Δx∥** que
  constitui o ataque. E12b (Jacobiano per-exemplo, forward diferenciável) validado (n=8,
  95% em ⊥).

### Leitura proposta (advisor-pending — guardrail 4)

Três linhas independentes convergem: **E3** (detecção independe do sucesso do ataque),
**E12** (detector lê Δx⊥ off-manifold, cego a Δx∥ funcional) e **E5** (a ‖Δx‖ casado o
eixo residual é textura/frequência — fgsm ≈ gaussian_noise — não adversarialidade).
Proposta de refinamento da tese *"Magnitude, Not Meaning"*: **o detector lê magnitude de
deslocamento off-manifold + textura da perturbação, não significado adversarial** — mais
afiado que "só magnitude", e sustentado por gap de especificidade ≈0 a ‖Δx‖ casado (E1/E5).
Decisões de narrativa/escopo (incorporar o eixo-textura; L4 rescope; SAE health;
E5 6-camadas; gap-CI do E4) ficam com Breno + orientadores.

---

## 2026-07-22 — E5: a figura-título (score↔‖Δx‖) — o teste de colapso [interpretação advisor-pending]

### O que rodou

`experiments/2026-07-22_collapse-e5/` (job 806642, CPU-only, 1:48, SHA a48b3fb).
Consome os artefatos de E1 (`2026-07-22_h2-matched-dx`), que tornou o teste possível:
os quatro benignos foram casados no eixo de **deslocamento de ativação ‖Δx‖** ao FGSM
(≈2.0 @ mlp_10) — antes os benignos ficavam em 0.19–0.59 e os suportes nunca
sobrepunham. Realizado @ mlp_10: fgsm 2.00, benignos 1.78–2.11 (sobrepostos).

**Não é teste de correlação.** UM único detector clean-vs-fgsm (logística sobre `z`
mean-pooled, grouped-CV k=5 via `detection.scores.grouped_cv_scores`); benignos
pontuados **out-of-sample pelo MESMO detector** (folds replicados, cada benigno
pontuado pelo fold-model que segurou fora a sua imagem-fonte — nunca entram no treino).
Score por-exemplo pareado ao ‖Δx‖ por-exemplo (`displacement.csv`, mlp_10). Teste F
aninhado (`analysis.collapse_test`): `family` adiciona poder sobre `poly(‖Δx‖)`?

### Achado

**Colapso FALHA em mlp_10.** `family_adds_power=True` (p=0.0, Δr²=0.373, F=1204,
n=8000). Score médio por família **no ‖Δx‖ casado ≈2.0**: fgsm **0.877**,
gaussian_noise **0.890**, random_dropout **0.519**, jpeg **0.291**, gaussian_blur
**0.206**. AUC do detector único = 0.9325 (bate com o z-fgsm de E1, 0.933). Guards:
`label_alignment_ok=True`, `fold_replication_max_abs_diff=0.0`.

Ou seja: a MESMO ‖Δx‖, o detector **não** dá o mesmo score — as curvas por família se
separam nitidamente. Este detector não lê magnitude pura de deslocamento; lê uma
direção/estrutura família-específica.

### Leitura (advisor-pending — guardrail 4, não decide narrativa)

- Resultado **contra** a tese "detector família-cego de magnitude" *nesta camada por
  este teste*. A figura-título, como pré-imaginada (um colapso), **não** se materializa
  em mlp_10.
- Nuance importante pra narrativa: o vizinho mais próximo do FGSM na curva é um benigno
  (**gaussian_noise**, 0.89 ≈ 0.88), não um cluster adversarial separado. Blur/jpeg/
  dropout ficam muito abaixo. O eixo que o detector lê parece "ruído-alta-frequência vs
  perturbação-suave/estruturada", não "adversarial vs benigno". Isso é consistente com
  o gap_z ≈ 0 de E1 (nenhuma especificidade adversarial), mas mostra que o detector
  **tem** poder discriminativo — só que ao longo de um eixo que não é adversarialidade.
- Só mlp_10 foi testado. E5 pode ser varrido nas 6 camadas de E1 (latents já em disco)
  — decisão de escopo do Breno. Nada de gate frozen tocado (E5 é [EXPLORATORY]).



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

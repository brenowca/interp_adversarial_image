# ANALYSIS_SPEC — Adversarial Introspection via SAEs (corrected protocol)

**Propósito.** Contrato do que o projeto analisa e *como*. Fixa as hipóteses,
seus gates frozen, o protocolo de detecção exigido, os controles metodológicos
que **devem** valer, e os experimentos. É a referência contra a qual o código é
auditado. Requisitos têm IDs (`R-*`) verificáveis.

Contexto: rewire metodológico de 2026-06-22/23 (CLUSTER_NOTES). Os números
canônicos antigos foram medidos com protocolo defeituoso (in-sample, pooled, sem
padronização, detector sub-otimizado); este spec define o protocolo correto.

---

## 1. Pergunta científica

A representação intermediária de um modelo de visão carrega um sinal
**adversarial-específico** (vs. perturbação off-manifold genérica), recuperável a
partir de um SAE treinado **clean-only**?

## 2. Hipóteses (pré-registradas, gates FROZEN — não relaxar)

- **H1 — invariância à magnitude.** Se o detector aprende *estrutura* adversarial
  (não magnitude ε), a AUC deve ser invariante a ε.
  **Gate:** `|Pearson r(ε, AUC)| < 0.3` ∧ `var(AUC) < 1e-3` ∧ `mean(AUC) > 0.95`,
  avaliado em `ε ≤ 0.012`.
- **H2 — especificidade adversarial.** O detector deve distinguir adversarial de
  perturbações benignas de **mesma norma L2**.
  **Gate:** `gap = AUC(FGSM) − max_família AUC(benigno matched-L2) > 0.3` ∧
  `max_família AUC(benigno) < 0.7`.

Falhar é publicável (resultado negativo pré-registrado). Estado atual: ambas
falsificadas; o re-run corrigido fortalece (H1 satura em 1.0 mas escala com ε;
H2 gap=0.06, benignos 0.85–0.94).

## 3. Protocolo de detecção exigido ("corrected protocol")

- **R-P1 — Grouped k-fold CV por imagem-fonte.** clean_i e pert_i (mesma imagem
  original perturbada) **nunca** em folds diferentes. Sem isso há leakage de
  identidade. (Implementado em `grouped_cv_auc`, `groups` = índice de imagem.)
- **R-P2 — Per-família.** Avaliar clean vs **UMA** família por vez. **Nunca**
  agrupar fgsm+stego (nem fgsm+benignos) na classe positiva.
- **R-P3 — Padronização.** `StandardScaler` ajustado **só no train fold**, aplicado
  a train e test.
- **R-P4 — Logística convergida.** LBFGS com `max_iter` suficiente (não SGD
  sub-treinado).
- **R-P5 — Seleção de camada honesta.** A camada do SAE/latents/eval é escolhida
  **explicitamente** (`--target-layer`), nunca pelo "first-key" silencioso. Se
  implícita, **warning** obrigatório.
- **R-P6 — Gate H2 simétrico.** `auc_on_fgsm` medido **do mesmo jeito** que os
  benignos (clean-vs-fgsm isolado, grouped-CV). Proibido usar um número pooled ou
  in-sample pro fgsm e isolado pros benignos.
- **R-P7 — Consistência de condição.** Um único head (maio, val_acc 0.952), seed
  fixa (42), `MAX_BATCHES ≥ 50` (1600 imgs/variante). H1 e H2 no mesmo head.
- **R-P8 — (opcional, flagged) Pureza SAE-clean.** O clean usado pra treinar o SAE
  segregado do clean usado pra avaliar o detector (A3). Default off; quando ligado,
  documentar.

## 4. Controles metodológicos (DEVEM valer por run; auditáveis nos artefatos)

- **R-C1 — matched-L2 MEDIDO.** A L2 por-imagem de **cada família benigna** é
  **medida** (não assumida do config) e fica dentro de **±20%** da L2 do FGSM
  ε=0.012 (alvo ≈ 20.5). O run **emite** esses números num artefato. ⚠️ Controle
  central do H2 — sem ele "matched-L2" é suposição.
- **R-C2 — SAE clean-only.** O SAE é treinado **apenas** em ativações limpas;
  auditável no log (`Training ... clean`, parents excluídos registrados).
- **R-C3 — Consistência de camada.** SAE, latents e eval referem-se à **mesma**
  camada; a camada é registrada no artefato.
- **R-C4 — Consistência de head.** H1 e H2 usam o **mesmo** head ckpt; registrado.
- **R-C5 — Sanity de L2 do FGSM.** FGSM ε=0.012 tem L2/imagem ≈ 20.5 (guarda contra
  regressão do bug de clip em espaço normalizado).
- **R-C6 — SAE health reportado.** FVE, L0, dead fraction emitidos (transparência;
  no protocolo corrigido NÃO são gate de inclusão, mas devem aparecer).

## 5. Experimentos

- **E1 — H1 ε-sweep.** 8 ε {0.001…0.032}, head maio, camada `encoder_layer_10`,
  protocolo corrigido. Saída: AUC(ε) → aplica gate H1.
- **E2 — H2 matched-L2.** clean vs {fgsm, 4 benignos matched-L2}, isolado,
  grouped-CV + gate. **Exige R-C1.** Reusa o SAE clean-only do ε=0.012.
- **E3 — Decomposição.** Por camada, AUC de detectores sobre {x, z, x̂, r, ‖r‖,…}.
  Pergunta: onde mora o sinal (latents vs resíduo)?

## 6. O que queremos analisar (perguntas de saída)

- **Q1.** H1 passa ou falha? (invariância à magnitude)
- **Q2.** H2 passa ou falha? (especificidade adversarial)
- **Q3.** O sinal é adversarial-específico ou **off-manifold genérico**? (benignos
  matched-L2 tão detectáveis quanto FGSM ⇒ genérico)
- **Q4.** Onde o sinal vive (representação `z`/`x̂`/`r`/`‖r‖`, e qual camada)?

## 7. Artefatos que cada run deve emitir

- **E1:** `magnitude_sweep_metrics.csv` — ε, AUC±std, SAE health por ε.
- **E2:** `metrics.json` — `per_family` (AUC±std), `gate` (R-P6) **E** um relatório
  de **L2 por família + FGSM** (R-C1).
- **E3:** `decomposition_metrics.csv` — camada × representação × AUC±std.

---

> Auditoria: cada `R-*` deve ser checável no código atual (CLIs `evaluate_detector`,
> `train_sae`, `encode_latents`, módulo `detection/evaluation.py`; scripts
> `cross_validation.sh`, `magnitude_sweep.sh`, `run_pipeline.sh`; sbatch do
> experimento `2026-06-23_corrected-rerun`; `generate_attacks.py` + configs
> `config/attack/benign_*.yaml`). Saída esperada: satisfeito / violado / parcial,
> com evidência `arquivo:linha`.

# Cluster pendencies

Append-only log of operational items that need human action (uncommitted pushes,
decisions to discuss with advisors, re-submissions etc). Convention from
`research-skills-claude/context/conventions.md`.

## 2026-05-28

- [x] ~~Decidir sobre `autoattack` em `requirements.txt`~~ — resolvido: Breno
  confirmou drop; commit local `d432816` ("env: drop unused autoattack pin").
  Origem: agente comentou a linha porque (a) `autoattack==0.1` não existe no
  PyPI e (b) o pacote não é importado em nenhum lugar do projeto. Fix
  desbloqueou o smoke setup no PCAD (job 788874 → 788975 OK).

- [x] `git push` dos commits locais — agente não pushuga (CLAUDE.md guardrail 1).
  Commits a push (do mais antigo pro mais recente):
  - `d432816` env: drop unused autoattack pin from requirements.txt
  - `ea79f36` docs: add CLUSTER_NOTES.md for operational tracking
  - `537bd21` chore(gitignore): anchor root rules and add experiments/ heavy paths
  - `170fada` exp(2026-05-28_fgsm-multiseed-mlp11): D3.b multi-seed FGSM
  - `d3c0ade` docs(CLUSTER_NOTES): track post-experiment commits pending push
  - `8403e04` exp(2026-05-28_fgsm-layersweep): D3.b sweep over 5 layers
  - `19190fa` docs(CLUSTER_NOTES): track layersweep commit pending push
  - `302363d` exp(2026-05-28_mlp-detector-mlp11): D3.b MLP detector on mlp_11 latents
  - `6fedde4` docs(CLUSTER_NOTES): track MLP detector commit pending push
  - `8b6dcb3` feat(models): add vit_l16 support to load_model + config
  - `65089f6` exp(2026-05-31_vit-l16-smoke): plumbing-only ViT-L pipeline run
  - `eeb326b` feat(cli): add finetune_head_vit_l (linear probe for ViT-L/16)
  - `294e31f` docs(CLUSTER_NOTES): track ViT-L smoke + finetune_head_vit_l pending push
  - `2b356c9` config(vit_l16): wire finetuned_head_ckpt after head training
  - `71283f6` docs(CLUSTER_NOTES): track ViT-L head ckpt wiring pending push
  - `d7dd227` exp(2026-06-01_fgsm-vit-l-multiseed): D3.b ViT-Large multi-seed FGSM
  - `d3a8fd8` docs(CLUSTER_NOTES): track ViT-L D3.b experiment pending push
  - `301af40` feat(sae): add TopKSparseAutoencoder + train_sae type dispatch
  - `0feccb9` exp(2026-06-01_sae-topk-mlp11): D3.b TopK SAE on mlp_11 latents
  - (próximo) docs(CLUSTER_NOTES): update push pending list

## 2026-06-03

### Push resolvido

- [x] Push concluído. `origin/main` está em `057b015` = `HEAD` local (0 commits
  ahead, branch limpa). A lista de pendências de push da seção 2026-05-28 foi
  integralmente pushada, **incluindo os dois commits que tinham ficado de fora
  dela**: o snapshot factual `D3b_RESULTS.md` e o commit de tracking que o
  precedeu. Não há mais nada pendente de push neste repo.

### D3.b — execução fechada, decisão pendente (gate ~15/jun)

Os 5 variantes pré-registrados do parking lot D3.b foram executados, arquivados
e consolidados em `D3b_RESULTS.md` (pacote factual pros orientadores). Resumo do
**que** cada um investigou e **o que saiu** — detalhe numérico completo,
comparações controladas e caveats estão no `D3b_RESULTS.md`; raw em
`experiments/<slug>/outputs/runs/*/metrics.json`.

Baseline herdado das Fases 0-3 (frozen): H1 falsificada (Spearman ρ(ε,AUC)=+0.98,
magnitude detector), H2 falsificada pelo gate (gap=0.12 pp).

1. **`2026-05-28_fgsm-multiseed-mlp11`** — a variância do resultado negativo é
   maior que o erro de medida? 5 seeds, ViT-B/16, mlp_10+11, ε=0.012.
   → AUC mean=0.6494 std=0.0170 (var=2.9e-4). Resultado estável entre seeds;
   SAE health 5/5 OK.

2. **`2026-05-28_fgsm-layersweep`** — a camada onde o SAE/detector vive muda
   H1/H2? Detector linear em mlp_0/3/6/9/11 (ViT-B/16, seed 42).
   → AUC range [0.547 (mlp_11) … 0.720 (mlp_3)], mas **só mlp_11 passou os SAE
   health gates** (demais falham FVE<0.9 com config vanilla padrão). Comparar AUC
   entre camadas é ruidoso pelo lado do SAE — só mlp_11 deu um SAE válido.

3. **`2026-05-28_mlp-detector-mlp11`** — a capacidade do detector é o gargalo?
   Detector MLP (hidden=256) vs linear, mesmas latents mlp_11.
   → AUC 0.6845 vs 0.5468 (Δ=+0.1377). Trocar linear→MLP move o número de forma
   mensurável; rodou local-friendly (16 s).

4. **`2026-06-01_fgsm-vit-l-multiseed`** — a escala do modelo muda H1/H2?
   ViT-L/16, mlp_22+23, mesmo protocolo de 5 seeds do #1 (precedido pelo smoke
   `2026-05-31_vit-l16-smoke`, só plumbing).
   → AUC mean=0.4905 std=0.0043 (Δ=−0.159 vs ViT-B; 3× mais apertado). SAE
   health 5/5 OK (FVE 0.994, dead 25-28%, perto do teto).

5. **`2026-06-01_sae-topk-mlp11`** — a parametrização do SAE é o gargalo? TopK
   k=128 sparsity-matched contra o vanilla L1, mesmas ativações mlp_11.
   → AUC 0.5990 vs 0.5468 vanilla (Δ=+0.0522). **SAE health falhou** no gate de
   dead features (45.8% vs teto 30%) — k=128 deixa ~metade do dicionário dead.

**Pendências humanas (conversa orientadores → Breno, guardrail 4):**

- [x] **Decisão D3.b (gate ~15/jun)**: resolvida com os orientadores —
  **H1∧H2 não reabrem; pivot pro paper de resultado negativo unificado com D5.b
  (stego)** + nova direção: aprofundar a análise da distribuição dos dados
  adversariais vs. dados de treinamento. Leitura registrada em `RESEARCH_LOG.md`
  (entrada 2026-06-03).
- [~] **JumpReLU** — fica descartado como caminho pra reabrir H1∧H2 (a decisão
  acima encerra essa busca). Não roda salvo se a análise de distribuição pedir.
- [ ] **Plots/figuras** dos artefatos raw não foram gerados (1ª passada só com
  números). Disponível se a reunião pedir.

## 2026-06-22

### Reconciliação do gap H2 — achados da investigação forense

Investigação da divergência FGSM ε=0.012 AUC **0.80 (Fase 3) vs 0.65 (D3.b
multiseed)** na config nominalmente idêntica. Rastreado tudo até os artefatos no
disco (`outputs/magnitude_sweep_v2/`, `outputs/cross_validation_20260423_201111/`
e `experiments/2026-05-28_fgsm-multiseed-mlp11/`). Conclusões:

- [ ] **Confound do head (causa raiz do gap).** 0.80 e 0.65 não são o mesmo
  experimento medido duas vezes — usaram **heads de linear-probe diferentes**.
  O head foi re-treinado em 28/mai (`outputs/checkpoints/vit_b16_cifar10.pt`,
  mtime 2026-05-28 10:39: **3 épocas, batch 128, val_acc 0.952**), sobrescrevendo
  in-place o head de abril (**1 época, batch 96, val_acc 0.9486**) que produziu o
  0.799/0.801 canônico. FGSM faz backprop pela cabeça ⇒ heads diferentes geram
  perturbações diferentes ⇒ AUC diferente. **O head de abril não existe mais no
  disco** (sem cópia em nenhum experiment dir). Tudo o mais é idêntico entre os
  dois lados: camada, max_batches=50, ε, detector logistic, classes, SAE health,
  seed 42, código de ataque (diff vazio). **Ação**: adotar o head de maio como
  canônico e re-rodar a cross-val H2 sobre ele (~8 min numa 4090) pra ter uma
  tabela H2 coerente com a curva H1 e o multiseed.

- [ ] **Defeito de rotulagem de camada (decisão p/ orientadores).** A AUC
  canônica do projeto é da **`encoder_layer_10` sozinha**, não "mlp_11" nem
  "mlp_10+11" como RESEARCH_LOG / D3b_RESULTS / glossário afirmam.
  `train_sae.py:59-65` pega "a primeira chave não-`labels`" do .pt; com hooks
  registrados na ordem [layer_10, layer_11], a chave 0 é sempre layer_10. O campo
  `target_layer: encoder_layer_11.mlp` nos `params.yaml` é **config morta** (não
  há flag de camada no `train_sae`). Vale pro multiseed e pro sweep da Fase 3
  (ambos hookam 2 camadas e silenciosamente usam só a 10). **NÃO** afeta o
  `2026-05-28_fgsm-layersweep`, que isola 1 camada por run (rótulos confiáveis lá).
  **Ação**: decidir com orientadores — relabel nos docs (mlp_10 está OK) OU fix
  de 1 linha no `train_sae` + re-run (se mlp_11 era o pretendido). Muda como a
  tese é enunciada.

- [ ] **L2 real por imagem das 4 famílias benignas.** Medir e registrar antes da
  escrita — fechar o flanco do `gaussian_noise` (L2 17.08 vs target ~20.5 no
  `cross_eval_report.json`; as outras 3 estão em 19.97–20.90, dentro de ±20%).

- [ ] **SAEgis no `RELATED_WORK.md`** (arXiv 2605.07447). Adicionar com
  posicionamento de não-scooping: faz a claim positiva de detecção sem os dois
  controles que definem a contribuição daqui (sweep de ε / benigno matched-norm);
  o resultado negativo deste projeto explica o ~99% F1 deles.

### Correção a um claim anterior

- Os artefatos das Fases 2/3 **não estão perdidos** (como dito numa sessão
  anterior). `outputs/magnitude_sweep_v2/` (curva H1 completa, com SAE+detector
  por ε) e `outputs/cross_validation_20260423_201111/` (tabela H2) estão no disco
  e são reproduzíveis.

### Refatoração metodológica — fonte única de avaliação (decisão + plano)

**Por quê.** A investigação expôs que o pipeline canônico mede a AUC de forma
**in-sample** (treina e avalia no mesmo conjunto — `evaluate_detector` carrega o
dir inteiro de latents), **pooled** (clean vs {fgsm, stego} juntos), **sem
padronização** e com detector **sub-otimizado** (5 épocas de Adam). A Part A, com
protocolo isolado+held-out+padronizado, dá clean-vs-fgsm ≈ **1.0** (vs 0.55–0.72
histórico) e clean-vs-stego ≈ **0.2** (anti-separável) — i.e., o "0.65" histórico
é em boa parte artefato de pooling + sub-otimização, não fraqueza da detecção.
Detalhe completo da comparação dos 4 eixos: ver sessão 2026-06-22.

**Decisão (Breno).** Corrigir **editando o código in-place**, com **fonte única
de verdade**, em vez de harness paralelo — o versionamento cobre o comportamento
antigo (reproduzível no SHA anterior). Preferência registrada na memória do
agente (`prefers-in-place-refactor-over-legacy`).

**Feito nesta sessão (fundação — NÃO muda número canônico ainda):**

- [x] **NOVO `src/adv_interp/detection/evaluation.py`** — fonte única:
  `grouped_cv_auc` (GroupKFold por **imagem-fonte** → clean_i/fgsm_i/stego_i no
  mesmo fold; padronização ajustada só no train fold; logística convergida LBFGS),
  `h2_gate` (gate H2 em Python, com `auc_on_fgsm` **isolado** — conserta o
  mal-rotulado do `cross_validation.sh`), `paired_groups`.
- [x] **Part A migrada** (`experiments/2026-06-22_sae-residual-decomp`) — removido
  o `eval_detector` privado; importa `grouped_cv_auc`; split único → **GroupKFold
  + CIs** (média±desvio nos folds). `params.yaml`: `split: grouped_kfold`,
  `n_splits: 5`.

**A refazer no pipeline (rewire canônico — re-deriva H1/H2/D3.b):**

| # | Arquivo | Mudança | Status |
|---|---|---|---|
| 3 | `cli/evaluate_detector.py` | medir via `grouped_cv_auc` **per-família**, não in-sample pooled; dispensa `detector.pt` pré-treinado | [x] reescrito + smoke OK (mlp_10: fgsm 0.9997±0.0005, stego 0.519±0.003) |
| 4 | `cli/train_detector.py` | tirar do caminho de medição (CV treina por fold) | [x] removido dos orquestradores; `train_detector.py` órfão (mantido p/ revisão) |
| 5 | `cli/train_sae.py` **+ `cli/encode_latents.py`** | `--target-layer` real (mata bug first-key, `train_sae.py:59-65` e `encode_latents.py:96-103`) + holdout de clean (pureza A3) | [x] `--target-layer` + `--clean-holdout-frac` (default off); smoke de integração OK (layer_10, fgsm 0.9996/stego 0.519) |
| 6 | `scripts/cross_validation.sh` | usar `h2_gate` com fgsm isolado; remover hack do `eval_fase1_v2` | [x] reescrito + smoke do gate OK (plumbing: gap c/ fgsm isolado) |
| 7 | `scripts/run_pipeline.sh`, `magnitude_sweep.sh`, `benign_perturbations.sh` | trocar two-step train→eval pela chamada CV única; `--target-layer` via env `TARGET_LAYER` | [x] swap OK; CSV writers ajustados p/ schema `per_family`; bash -n OK |
| 8 | — | re-rodar H1/H2/D3.b no head de maio + atualizar docs/figuras | [ ] |

Passos 3–7 **mudam o significado dos números canônicos** → re-derivar e validar,
não editar-e-seguir. Commits **locais** (sem push — guardrail 1).

## 2026-06-30
- [ ] git push da `main` — 2 commits locais novos (guardrail 1, agente não pusha):
  - `c136251` feat(h2-v2): matched-L2 benigns @ε=0.004 + stego/ASR em cross_validation
  - scaffold+submit `exp(2026-06-29_h2-v2-eps0004)` (job 798311)
- [ ] job 798311 (H2-v2 @ε=0.004): ao terminar, registrar gate/L2/ASR no RESEARCH_LOG + tabela `2026-06-24`.
- [ ] git push: +commits `c136251..8f3ce36` (h2-v2 + decomp-eps0004 scaffolds/results).
- [ ] job 798339 (decomp x-vs-z @ε=0.004, E3 não-saturado, CPU): ao terminar, comparar gap_x vs gap_z(0.199) + registrar no RESEARCH_LOG.

## 2026-07-02

- [x] **Fase 5 CONGELADA no PLAN.md** (2026-07-02). Gates G5.3 e A5.4-a/b
  congelados nos defaults propostos, com justificativa inline + em
  `DESIGN_CHOICES.md` §D12. Racional do congelamento: valores de pré-registro só
  precisam ser *principiados e fixos antes dos runs julgadores*, não únicos; os
  runs que G5.3 julga (ε=0.002/multi-seed/multi-camada/logit) não rodaram, então
  o congelamento é válido apesar do gap v2 (ε=0.004) já visto. Não relaxar
  pós-facto (guardrail 3).
  - G5.3: `gap_z − 2·CI > 0.05` @ ε∈{0.002,0.004}, ≥2 camadas, ≥5 seeds;
    anti-condição em escala logit.
  - A5.4-a: ASR≥0.5 ∧ deslocamento ≤ p95 clean ∧ AUC_best_zoo ≤ 0.6.
  - A5.4-b: ASR<0.2 antes de entrar na banda clean. Zona [0.2,0.5) = reportar curva.
  - Teto ε do atacante = 0.032.
- [ ] **Decisão de escopo 5.4 (workshop vs capítulo de tese) SEGUE PENDENTE** —
  execução da 5.4 aguarda o zoo (5.2) + esta decisão. Registrar antes de submeter
  qualquer job da 5.4.
- [ ] **CLAUDE.md operacional criado na raiz** (contrato do agente: guardrails,
  scaffold, fonte única de avaliação, sanity checks §5, loop de reporte).
  Revisar e commitar se aprovado.
- [ ] Pendências de 2026-06-30 seguem abertas: registrar v2 no RESEARCH_LOG;
  pushes `c136251..8f3ce36`.

### 2026-07-02 (sessão Fase 5 — arranque paralelo 5.1/5.2)
- [ ] git push: 15 commits locais novos (01f7b04..0fa47c0) — h2-v2/decomp + Fase 5 (signals, zoo, PGD prep+scaffold).
- [~] **Trilha B (5.2 zoo)** job 798793 RUNNING (CPU, tupi5): S6/S7/S8 + N1/N2/N3 @ε=0.004; S1-S5 lidos do decomp. Ao terminar: consolidar tabela + registrar.
- [~] **Trilha A1 (5.1a PGD)** job 798796 RUNNING (poti5): H1 sweep + mede L2@0.004. Ao terminar: decidir calibração benigna do H2 PGD (pgd_l2.json) e rodar H2.
- [ ] **Trilha A2 (5.3)**: scaffold pendente + custo estimado (~3-4 GPU-h + ~6 CPU-h) — aguarda OK de compute do Breno antes de submeter.
- [ ] **Fix aplicado** evaluate_detector.py: família positiva genérica (fgsm|pgd) — additivo, re-deriva nada de fgsm mas muda a fonte única; validado por compile + segue o gate H2 igual.
- [~] **5.3 gap-robustness** array 798863 (0-9) RUNNING — smoke 798861 passou. Ao terminar: aggregate.py → veredito G5.3.

### 2026-07-21 (attack-plan library build — units A-F)
- [x] Tests-first library for EXPERIMENT_PLAN_ATTACKS.md: 8 contract tests → 5 parallel
  agents (A-E) + F in-house → 17/17 pytest green; frozen evaluation.py/signals.py 0 diff.
  Commits: 71b949c (tests), 39534e4 (units A-F), 8e28c06 (CLAUDE 2GB note).
- [ ] git push: now 31 commits ahead of origin/main (01f7b04..HEAD) — Breno's action.
- [ ] **Real-data validation deferred to a compute node** (login node ~2GB, can't load a
  full activation family ~1GB×N). Next: sbatch the keystone smoke (compute_displacement +
  emit_scores on frozen mlp_10 acts → collapse_test → E5 overlap figure), then the
  experiment scaffolds (E1/E2/E5/E6/E7/E8/E9/E12) which all read GB activations.
- [ ] torchattacks-3.5.1 added to requirements + venv (Agent B); dev-only pytest installed.

### 2026-07-21 (research status report)
- [x] `RESEARCH_REPORT_2026-07-21.md` written (exec summary + evidence-by-claim + E1-E13
  roadmap with "already covered" column + T1-T9 threats). Committed locally.
- [ ] git push: report commit on top of 01f7b04..HEAD backlog — Breno's action.
- [ ] Breno review of the report, esp. §4 execution reading and C8 wording (touch
  interpretation); update EXPERIMENT_PLAN_ATTACKS.md with the "already covered"
  overlaps (E1≈2026-06-29 run, E2@mlp_10, E3 ASR, E8≈zoo S8) if confirmed.

### 2026-07-21 (E6 ‖Δx‖ axis — PGD activation displacement)
- Job **806203** COMPLETED (00:06:50): `experiments/2026-07-21_pgd-displacement/`
  (tupi,poti,cidia; CPU-only, 32G). Pure reuse of PGD (h1_sweep 8 ε) + FGSM
  (decomp-eps0004) activations → per-image ‖Δx‖ at mlp_10 + summary CSV. SHA-pinned
  @ 643dd6c. Result: PGD mean ‖Δx‖ 1.240→3.106 across ε 0.001→0.032; FGSM ε=0.004
  = 2.001, inside the PGD range (PGD ε=0.002 ≈ FGSM ε=0.004 → matched-‖Δx‖ pair).
  Artifacts: `outputs/pgd_displacement_summary.csv` + `outputs/displacement_per_image/`.
- [ ] uncommitted: new experiment dir `experiments/2026-07-21_pgd-displacement/`
  (README/params/sbatch/logs/outputs) — commit + push is Breno's action.

## 2026-07-21
- [ ] E9 token-resolved stego probe (defends L4) — job 806204 submitted (tupi,poti,cidia; CPU; ~50min).
      exp: experiments/2026-07-21_stego-token/. Reuses frozen mlp_10 ε=0.004 clean/stego acts.
      Views: meanpool/cls/maxpool + 197-token per-token scan via frozen grouped_cv_auc.
      On completion: fill README Results, draft RESEARCH_LOG entry (verdict L4 safe vs rescope — advisor-pending if narrative).
- [ ] git: experiments/2026-07-21_stego-token/ is untracked (driver/params/README/sbatch) — pending commit (Breno pushes).
- [ ] E8 Mahalanobis-on-raw-x baseline (Lee 2018; reviewer's mandatory OOD baseline) — job 806206 submitted (tupi,poti,cidia; CPU; ≤1h).
      exp: experiments/2026-07-21_mahalanobis/. Imports grouped_cv_mahalanobis UNMODIFIED; reuses frozen decomp mlp_10 ε=0.004 (all families incl ctrl/stego) + gap-robustness mlp_0/6/10 ε∈{0.002,0.004} seeds 42..46.
      Feature = mean-pooled raw x; compares maha_auc vs logit-x refs (decomposition_metrics.csv + gap cells). Outputs maha_vs_logit.csv + maha_gap_per_seed.csv.
      On completion: fill README Results; report whether generic Mahalanobis reproduces the logistic-probe pattern (generic-displacement support) or is weaker.
- [ ] git: experiments/2026-07-21_mahalanobis/ is untracked (driver/params/README/sbatch/meta) — pending commit (Breno pushes).

### 2026-07-21 (E7 CW-L2 minimal-norm attack)
- Job **806205** submitted (SMOKE, MAX_BATCHES=3): `experiments/2026-07-21_cw-attack/sbatch/job.sh`
  (tupi,poti,cidia; 1 GPU, 32G, 1.5h). CW-L2 the successful low-input-norm anchor (E7).
  SHA-pinned @ 643dd6c. Reuses clean-only ε=0.004 SAE (mlp_10, encode-only).
  Pipeline: generate_attacks(cw) → collect_activations → compute_asr → encode_latents
  → evaluate_detector(grouped-CV clean-vs-cw) → compute_displacement(‖Δx‖ mlp_10)
  → input-L2 (norm+pixel). Full run (MAX_BATCHES=50) pending smoke pass.
- [ ] git: experiments/2026-07-21_cw-attack/ untracked (meta/params/README/sbatch) — pending commit (Breno pushes).

### 2026-07-21 (E4 statistical-rigor package — nulls + gap CI)
- Job **806210** submitted: `experiments/2026-07-21_stat-package/sbatch/job.sh`
  (tupi,poti,cidia; CPU-only, 32G, 1h). Reporting-only over FROZEN mlp_10 z-latents
  (ε=0.004); additive to the frozen H2 gate — no re-attack, no SAE retrain, frozen
  evaluation.py/signals.py untouched. SHA-pinned @ 643dd6c. Uses
  adv_interp.detection.uncertainty (bootstrap_auc_ci / paired_gap_ci /
  label_permutation_null) UNMODIFIED.
  (b) clean-vs-clean null (10 random splits, expect ≈0.5); (c) label-permutation null
  clean-vs-fgsm (n_perm=200); (a) H2 gap = AUC(fgsm)−AUC(benign_gaussian_blur) point +
  paired bootstrap CI (2000) + 5-seed spread from gap_robustness_summary.csv.
  On completion: fill README Results table from outputs/stat_package.json; draft
  RESEARCH_LOG entry (interpretation advisor-pending — narrative touch).
- [ ] git: experiments/2026-07-21_stat-package/ untracked (stat_package.py/params/README/sbatch) — pending commit (Breno pushes).
- [ ] E9 resubmitted as job 806219 (806204 cancelled: serial 197-token scan too slow — each
      768-dim logistic ~20s/fold). Fix: joblib-parallel per-token scan across 16 CPUs, BLAS
      pinned to 1 thread/worker, walltime 2h. Pooled numbers from 806204 already validated
      (meanpool 0.5422 == decomp baseline 0.5423).

### 2026-07-21 (E12 j-space Jacobian decomposition — FIRST real-data run of compute_jacobian.py)
- Job **806221** submitted: `experiments/2026-07-21_jacobian/sbatch/job.sh`
  (tupi,poti,cidia; 1 GPU, 32G, 45 min). SHA-pinned @ 8740fea (compute_jacobian.py +
  jspace.py committed there). Reuses ε=0.004 attack IMAGES from
  2026-06-23_corrected-rerun (clean/fgsm, paired). Stages: smoke_e12a (32 pairs) →
  e12a_full (1600 pairs, J=W exact, projection-ablation AUC full/⊥/∥) → e12b_tiny
  (8 imgs, differentiable forward @ mlp_10, NON-FATAL) → e12b_64 (only if tiny ok).
  E12b isolated via --e12b-max-images 0 in the E12a stages so a crash there cannot
  destroy E12a metrics.json. No source edits; jspace/evaluation/signals untouched.
- [ ] git: experiments/2026-07-21_jacobian/ untracked (README/params/sbatch) — pending commit (Breno pushes).

### 2026-07-21 (E3 success rates + success-conditioned detection AUC)
- Job **806222** submitted: `experiments/2026-07-21_success-conditioned/sbatch/job.sh`
  (tupi,poti,cidia; 1 GPU, 32G, 40 min). SHA-pinned @ 8740fea. Pure analysis over the
  2026-06-23 corrected-rerun H1 sweep (ε ∈ {0002,0004,0008,0012}): per-example flips
  (per_example_flips, one model forward on saved clean/fgsm images) + out-of-fold
  z-latent detector scores (grouped_cv_scores) → success_conditioned_auc (min_n=30,
  I-3 power caveat). In-job smoke (ε=0004, 4 batches) runs before the full pass.
  Outputs: outputs/success_conditioned.csv + metrics.json.
- [ ] git: experiments/2026-07-21_success-conditioned/ untracked (driver.py/params/README/sbatch) — pending commit (Breno pushes).
- [x] E9 job 806219 COMPLETED (~3.5 min, cidia). Results in
      experiments/2026-07-21_stego-token/outputs/token_probe_metrics.json + README.
      meanpool 0.5422 (==decomp x 0.5423) / cls 0.5174 / maxpool 0.5118 / best-per-token
      0.6668 (token 5; coherent cluster tokens 1-6 @0.60-0.67, rest of 197 at chance).
- [ ] ADVISOR-PENDING (Breno, narrative): E9 gate → stego IS detectable per-token (localized
      ~6-token signal) though undetectable when pooled → per pre-registered E9 rule, **L4 must
      be rescoped to the pooled instrument** (CW carries the low-displacement anchor alone).
      Do NOT rewrite the paper's L4 claim without Breno. Draft RESEARCH_LOG entry pending.
- [ ] git: experiments/2026-07-21_stego-token/ untracked; CLUSTER_NOTES edits — pending commit (Breno pushes).

### 2026-07-22 (E1 h2-matched-dx — keystone for E5)
- Job **806592** submitted SMOKE (MAX_BATCHES=3, CALIB_BATCHES=3):
  `experiments/2026-07-22_h2-matched-dx/sbatch/job.sh` (tupi,poti,cidia; 1 GPU, 32G,
  4:30h). SHA-pinned @ 188924b. E1 = H2 re-run @ FGSM ε=0.004 with benigns matched on
  the ACTIVATION-displacement axis ‖Δx‖ @ mlp_10 (calibrate_dx.py → benign_*_dx.yaml,
  generated at run time), 6 layers {mlp_0,3,6,9,10,11}, + per-example ‖Δx‖
  (compute_displacement) and per-example scores (emit_scores) as the E5 inputs.
  [EXPLORATORY/additive] — frozen ε=0.012 gate untouched.
  Outputs: outputs/{decomposition_metrics.csv, displacement.csv, scores.csv,
  h2_matched_dx_summary.json, calib/dx_calibration.json}.
- [ ] FULL run pending smoke PASS: sbatch experiments/2026-07-22_h2-matched-dx/sbatch/job.sh
- [ ] git: experiments/2026-07-22_h2-matched-dx/ untracked (README/params/meta/sbatch/
      calibrate_dx.py/decomp_driver.py/run_pipeline.sh) + .gitignore edit — pending commit (Breno pushes).

### 2026-07-22 (E5 collapse-e5 — the title figure)
- Job **806639** submitted: `experiments/2026-07-22_collapse-e5/sbatch/job.sh`
  (tupi,poti,cidia; CPU-only, 8 CPU, 32G, 30m). SHA-pinned @ a48b3fb (worktree + src on
  PYTHONPATH). E5 = score↔‖Δx‖ COLLAPSE test (NOT correlation): ONE clean-vs-fgsm
  logistic on mean-pooled SAE latents z (held-out grouped-CV via
  detection.scores.grouped_cv_scores), benigns scored out-of-sample by the SAME
  detector (held out by source); pair per-example score with per-example ‖Δx‖
  (E1 displacement.csv, mlp_10); analysis.collapse_test nested F-test. Read-only reuse
  of E1 (2026-07-22_h2-matched-dx) latents + displacement.csv — no GPU/attack/SAE.
  Outputs: outputs/{metrics.json, collapse_table.csv, collapse_e5_mlp_10.png}.
- [ ] git: experiments/2026-07-22_collapse-e5/ untracked (README/params/meta/sbatch/
      collapse_driver.py) — pending commit (Breno pushes).
- Job **806639** FAILED (too-strict guard: float32 vs float64 in benign fold replication
  vs grouped_cv_scores, max|Δ|=0.05). Fixed (load latents as float64). Re-run **806642**
  COMPLETED (1:48, tupi1), fold_replication Δ=0.0, label_alignment_ok.
- **E5 verdict:** `family_adds_power=True` (p=0.0, Δr²=0.373, F=1204, n=8000) → the
  clean-vs-fgsm detector score does **NOT** collapse onto one family-blind ‖Δx‖ curve at
  mlp_10. Per-family mean score @ matched ‖Δx‖≈2.0: fgsm 0.877, gaussian_noise 0.890,
  random_dropout 0.519, jpeg 0.291, gaussian_blur 0.206. Single detector AUC(z)=0.9325
  (matches E1 z fgsm 0.933). Figure: outputs/collapse_e5_mlp_10.png.
- [ ] **ADVISOR (narrative, guardrail 4):** E5 collapse FAILS at mlp_10 — detector reads
      a family-specific direction beyond pure ‖Δx‖ magnitude. But FGSM's nearest curve is
      a *benign* family (gaussian_noise), so the axis looks like "noise-like vs smooth"
      not "adversarial vs benign". Whether this reopens H2 / changes the title-figure
      claim is Breno's call. (Only mlp_10 tested; E5 could be swept over the 6 layers.)
- [ ] draft RESEARCH_LOG entry for E5 added (interpretation marked advisor-pending).

## 2026-07-23
- Job **806927** submitted (`experiments/2026-07-23_jpeg-matched-l2-dx/`, partitions
  tupi,poti,cidia, CPU-only, ≤40min): ‖Δx‖ of benign_jpeg_compression (matched-L2,
  ε=0.004) @ mlp_10 (canonical, same acts_mlp10 base as the 2026-07-21 smoke) + mlp_11,
  plus stego (perturbation control, NOT matched) at both layers — closes the paper's
  fig_amplification "JPEG not measured" caveat. Pure reuse of frozen activations
  (2026-06-30_decomp-eps0004 / 2026-06-29_h2-v2 / 2026-06-23_corrected-rerun); nothing
  regenerated. mlp_0/3/6/9 activations don't exist for these families → not measured.
- [ ] git: commit 47223f0 (scaffold) pending push (Breno pushes, guardrail 1).
- Job **806927** COMPLETED (2:01, cidia, exit 0:0). jpeg matched-L2 ‖Δx‖ @ mlp_10 =
  0.284±0.165 (n=1600) — dentro da faixa benigna pré-declarada (dropout 0.215 < jpeg <
  blur 0.586; FGSM 2.001). stego 0.090±0.092. Sanity: l2_match (rel_err 0.0),
  clean_alignment, labels — todos OK. Fonte:
  experiments/2026-07-23_jpeg-matched-l2-dx/outputs/displacement_summary.json.
  README Results + RESEARCH_LOG entry preenchidos (factual, sem advisor-pending).
- [ ] **PAPER REPO** (`interp_adversarial_image_paper`, não tocado nesta sessão):
      atualizar `figs/src/fig_amplification.py` para adicionar o ponto jpeg lendo
      `experiments/2026-07-23_jpeg-matched-l2-dx/outputs/displacement_summary.json`, e
      remover da legenda de `fig:amplification` a frase "JPEG's displacement was not
      measured in this run".
- [ ] git: commits do dia (scaffold 47223f0 + resultados/log) pendentes de push (Breno).

## 2026-07-23 (sessão multi-seed E1)
- Scaffold `experiments/2026-07-23_h2-matched-dx-multiseed/` (commit ed60af3):
  replicação 5-seed {42..46} do E1 matched-‖Δx‖ (hoje single-seed, resultado-dobradiça
  do paper). Expectativa pré-registrada no README ANTES de rodar (REPLICA/REVERTE/
  AMBÍGUO @ mlp_10∧mlp_11, barra 0.05, std populacional). Calibração REUSADA do seed
  42 (E1 outputs/calib), verificação within_tol ±20% por família por seed. 1 job/seed
  (≤1h), decomp com mlp_10/11 primeiro (walltime-cut safe).
- Job **806936** submitted: SMOKE array=0 (seed 42, MAX_BATCHES=3) — valida reuse dos
  _dx.yaml + alignment check + metrics.json + chain de 8 stages.
- [ ] git: commit ed60af3 (scaffold) pendente de push (Breno pushuga, guardrail 1).
- SMOKE 806936_0 COMPLETED (3:40, tupi3, exit 0): chain 8 stages OK; matched_dx_ok,
  clean_alignment_ok, labels_align_ok todos True; aggregate.py trata FVE-inválido e
  n<2 corretamente. Artefatos de smoke removidos antes do full.
- Job **806937** submitted: FULL array 0-4 (seeds 42-46, MAX_BATCHES=50, 1 job/seed,
  ≤1h cada, ~3.9 GPU-h total estimado).
- Job **806937_[0-4]** COMPLETED (5/5, 24-42 min/seed, tupi3/cidia, exit 0:0).
  **VEREDITO pré-registrado: REPLICA** — mlp_10 gap_z −0.0627±0.0028, mlp_11 gap_z
  −0.0760±0.0049 (mean+2std < 0.05 nas 4 células do gate, x e z). Sanity 5/5:
  matched_dx_ok 25/25, alignment OK, ASR 0.762-0.785, FVE gate layers ≥ 0.937.
  Fontes: experiments/2026-07-23_h2-matched-dx-multiseed/outputs/{multiseed_summary.csv,
  multiseed_verdict.json,runs/seed*/metrics.json}. README + RESEARCH_LOG preenchidos.
- [ ] **DECISÃO Breno/advisor**: dead_feature_fraction @ mlp_11 > 0.30 em seeds 44
      (0.349) e 45 (0.311), FVE passa — a validade z deste run foi FVE-only (spec);
      se dead-bound também invalida z, gap_z mlp_11 fica −0.0791 (n=3), veredito
      inalterado. Registrado no README (caveat) e RESEARCH_LOG.
- [ ] **PAPER REPO** (não tocado): Table 6 adicionar ±std; fig_gap_regimes barra
      matched-‖Δx‖ ganha error bar; Limitations "The decisive run is single-seed"
      reescrever/remover — consumir outputs/multiseed_summary.csv.
- [ ] git: commits da sessão multi-seed (scaffold ed60af3 + notes + resultados)
      pendentes de push (Breno pushuga, guardrail 1).

## 2026-07-25 (sessão min-displacement CW)
- Scaffold `experiments/2026-07-25_min-displacement-cw/` (commits 65c4be1 + e8abd0b):
  ocupa por construção a célula vazia da matriz de desenho §0 (significado adversarial
  a deslocamento de escala benigna). **Código novo** `src/adv_interp/attacks/
  cw_min_displacement.py` (NÃO é torchattacks.CW — aquele minimiza L2 de INPUT, que é
  o E7): minimiza ‖Δh_mlp10‖² + c·max(margin,−κ), tanh reparam em pixel [0,1], Adam
  interno + busca binária externa em c. Contract tests em `tests/test_cw_min_displacement.py`
  (sucesso⇒flip, monotonicidade da busca em c, clip em [0,1], ‖Δx‖ consistente com
  compute_displacement). Pré-registro (piso = UPPER BOUND; ramos 1/2/3; banda benigna
  0.30 ancorada em jpeg matched-L2 0.2836) escrito ANTES do full.
- Job **807618** SMOKE COMPLETED (4:32, poti5/RTX 4070, exit 0): 8 estágios OK, os 7
  artefatos escritos, sanity all-green (clean_alignment_ok, ‖Δx‖ interno vs canônico
  diff 3.7e-6, pixel box OK, ASR 1.000 interno == compute_asr). Throughput medido:
  9.78 s/imagem/1000 passos fwd+bwd.
- Job **807621** FULL submitted (1600 imgs, STEPS=112 BSS=8 c_init=0.1 → 896 passos/
  imagem ≈ **3.9 GPU-h** estimadas, dentro do guardrail de 4 GPU-h). O brief pedia
  ~200 passos internos e 7-9 externos (= 6-8 GPU-h); realoquei o orçamento para mais
  passos EXTERNOS a partir de c menor (o que de fato derruba ‖Δx‖ — smoke mostrou ASR
  1.0 em todo c testado e ‖Δx‖ ainda caindo no último passo). Viés explícito: busca
  menos convergida só SUPERESTIMA o piso, que já é reportado como upper bound.
- [ ] **DECISÃO Breno**: `z@mlp_11` usa o SAE clean-only reusado de 2026-07-22 E1, cujo
      `dead_feature_fraction` = 0.366 **falha** o gate de 0.30 (FVE 0.947 passa). Gate
      reportado como medido, NÃO relaxado — mesma pendência já aberta em 2026-07-23.
- [ ] git: commits desta sessão pendentes de push (Breno pushuga, guardrail 1).
- Job **807621** FULL COMPLETED (04:40:52, poti5, exit 0) e **807686** re-análise
  COMPLETED (09:23, exit 0). Resultado em `outputs/full/` (README + RESEARCH_LOG
  preenchidos): piso ‖Δx‖ @ mlp_10 mediana **0.2980** (IQR [0.2353, 0.3679]) sobre 1536
  imagens clean-correct, ASR 1.0000; ramo 1 pré-registrado (banda benigna 0.30) **por um
  fio** — 50.7% dos pisos ≤ 0.30.
- **Dois bugs pegos pelos sanity checks do próprio run** (ataque NÃO re-rodado; só o join
  downstream estava errado):
  1. `collect_activations` renumera saída como `batch_{índice de enumeração}` sobre
     `sorted(glob)` → reler ordenado **permuta** os blocos assim que há ≥11 arquivos
     (`batch_10` < `batch_2`): ativação `batch_10` continha o bloco `batch_18` dos
     records. `analyze.py` agora casa vetores de labels bloco a bloco (bijeção
     verificada). Cross-check atacante-vs-`compute_displacement`: 0.548 → **6.66e-07**.
     **Smoke de 3 batches não pega** (permutação = identidade). ⚠️ Risco latente para
     QUALQUER join por-exemplo futuro no repo — vale considerar emitir um id de imagem
     explícito em `collect_activations` (proposta, não executada).
  2. 64 imagens (= 1 − clean_acc 0.96) já classificadas errado "vencem" no passo 0 com
     deslocamento zero. Floor set agora condiciona em clean-correct (`clean_predictions.py`),
     o que remove 64 zeros e move a manchete para CIMA (0.2932 → 0.2980).
- [ ] **DECISÃO Breno/orientadores (escopo/narrativa, guardrail 4)**: a deslocamento
      casado (piso 0.2980 vs jpeg 0.2836) a AUC z é **0.9897 vs 0.6038** — formato do ramo
      (b) pré-declarado do E7 ("estrutura visível além do deslocamento ⇒ muda a conclusão
      do paper, não o critério"). NÃO interpretado. Explicação alternativa viva: a
      perturbação de input do piso é enorme (L∞ pixel 0.1369 vs jpeg), então pode ser
      direção OOD induzida pelo input, não estrutura adversarial. Separar exige controle
      que este run não tem (benigno casado no L∞ do piso, ou o mesmo ataque restrito a
      norma de input tipo-jpeg). **Não submeti nada disso** — é decisão de escopo.
- [ ] git: commits desta sessão (scaffold 65c4be1, pin e8abd0b, smoke/full/re-análise)
      pendentes de push (Breno pushuga, guardrail 1).
- **Bug de disco (corrigido)**: `torch.save` sobre um SLICE serializa o storage inteiro —
  cada batch adversarial de 19 MB virou arquivo de 963 MB (48.17 GB no run). `run_attack.py`
  agora faz `.clone()` antes de salvar; job **807690** recompactou os 50 arquivos existentes
  com verificação sha256 por arquivo (conteúdo idêntico): **48.17 GB → 0.96 GB**, 47 GB
  devolvidos ao /home compartilhado. Nada disso afeta números — os valores sempre foram
  corretos, só o empacotamento era desperdício.

## 2026-08-29

- **Plano de limpeza de disco de `experiments/` (~1,02 TB → ~60 GB) — PLANEJADO, nada
  deletado ainda.** Levantamento por classe de artefato feito nesta sessão. Deletáveis:
  dirs de ativações (`acts/`, `activations/`, `act/`) e ataques baratos regeneráveis
  (`atk_*`, `attacks/` de FGSM/PGD/benignos) em todos os experimentos — regeneram do
  SHA + seed em minutos de GPU. **Keep-set acordado com Breno**:
  1. Todos os `sae_*/sae/` (`sae.pt` + `sae_health.json`, ~660 MB / 105 SAEs).
     ⚠️ 88 deles estão UNTRACKED dentro dos dirs gitignorados a deletar (`runs/`,
     `work/`) — resgatar e commitar ANTES de qualquer `rm`.
  2. Todos os dirs de latents (~2,8 GB total) — base pra análise de distribuição
     z-space e refit de detectores.
  3. `detector.pt`/`metrics.pt`/CSVs/metrics.json — já tracked.
  4. **`gen/` dos experimentos CW** (cw-attack 2,7 GB + min-displacement-cw 0,9 GB) —
     imagens CW custaram GPU-horas, único ataque caro de regenerar.
  5. **Playground canônico de ativações**: `2026-07-23_h2-matched-dx-multiseed/outputs/`
     `runs/seed42/work/acts` (33 GB; seed 42, 6 layers, 7 famílias) — mantido íntegro
     pra análise de distribuição de ativações sem re-submeter job.
  6. **Exemplos de imagens de ataque pra reports/artigos**: antes de deletar `atk_*`/
     `attacks/`, extrair ~1 batch (32 imgs, ~19 MB) por família — par (clean, perturbada)
     da MESMA fonte; cada dir de ataque já contém seu próprio `clean/` alinhado, então
     extrair par a par do mesmo dir garante alinhamento. Famílias: FGSM (multiseed
     seed42), 4 benignos (idem), PGD (`2026-07-02_pgd-h1h2/h1_sweep/*/attacks`),
     CW já coberto pelo item 4. Nota: `.gitignore` tem `*.png` global — exportar PNGs
     de figura exigirá exceção no .gitignore ou manter os `.pt` de exemplo.
- [x] **Execução da limpeza pendente de go explícito do Breno** (ordem: resgatar SAEs →
      commitar → extrair exemplos → deletar acts/attacks → registrar aqui os GB liberados).
- **Limpeza EXECUTADA (go do Breno na sessão)**: `experiments/` **1.018 GB → 40 GB**
  (+ ~660 MB movidos pra objects do git no resgate dos SAEs). Deletados somente
  ativações (`acts/activations/act`) e ataques baratos (`atk_*`/`attacks` de
  FGSM/PGD/benignos/stego); script arquivado no scratchpad da sessão, alvos por
  experimento idênticos ao plano acima. Verificação pós-rm: 105/105 `sae.pt` no
  disco e no git (commit 7c370ff), 90 dirs de latents intactos, playground
  `seed42/work/acts` 33 GB intacto, `gen/` dos CW intactos, MANIFEST.sha256 dos
  22 exemplos confere (commit 2110def cria `experiments/2026-08-29_attack-examples/`).
  Os arquivos pequenos tracked de `cw-attack/outputs/smoke/` (não-citáveis, KB)
  foram apagados junto com o dir e **restaurados via git checkout** — working tree
  limpo. CW smoke pesado (501 MB) e vit-l16-smoke heavy deletados.
- [ ] **Decisão Breno**: commitar ou não os 22 batches de exemplo (~405 MB) de
      `2026-08-29_attack-examples/examples/` (hoje no disco, gitignorados; dobrariam
      o footprint via objects). README + MANIFEST já tracked.
- [ ] git push pendente: 7c370ff (resgate 88 SAEs), 2110def (attack-examples) e o
      commit desta nota (Breno pushuga, guardrail 1).

## 2026-10-07 (sessão local — plano de journal)

- Nova frente: `JOURNAL_V3.md` (seis pontos da revisão AAAI-27, gates com freeze status). `CLAUDE.md` §7 aponta para ele.
- `experiments/2026-10-07_p1-calibration-cell/`: calibração do critério do P1 na célula já publicada (mlp_10, z, seed 42), local/CPU. PNG gitignored — regenerar com o comando do README.
- [ ] **Pendência humana:** congelar P1 (representação primária `x` vs `z`); P2–P6 após reunião com orientadores (2026-10-09).
- [ ] git: commit desta sessão pendente de push (Breno, guardrail 1). Nada roda no PCAD antes do pull.

## 2026-10-07 (sessão PCAD — JOURNAL_V3 Step 0 + P1 passos 2–3, outcome-blind)

- Exp dir: `experiments/2026-10-07_p1-single-detector/` (README tem tudo com fontes).
- **Step 0 — playground ≠ E1 seed 42 para noise e dropout.** Labels, blur, jpeg idênticos
  (‖Δx‖ ≤ 1e-6), FGSM ≤ 4e-3, mas gaussian noise / random dropout são **outras realizações**
  (‖Δx‖ max |Δ| 3.56 @ mlp_10). Causa verificada por smoke: o RNG CUDA dos benignos depende
  do **modelo de GPU** (E1 = poti5 RTX 4070; playground = tupi3 RTX 4090). Regenerar o
  seed 42 em poti reproduz E1 **bit-exato** (4 benignos, ‖Δx‖ e z, 6 layers; FGSM ≤ 2e-3) —
  job 829402. ⚠️ Vale para qualquer regeneração futura (P2 inclusive): rodar no MESMO
  modelo de GPU do run de referência, senão noise/dropout mudam.
- **P1 passo 2**: `collapse_driver.py` generalizado in place (363860a; trava de freeze:
  recusa célula ≠ calibração enquanto P1 `[TO FREEZE]`). Caminho de estatística
  bit-exato com os scores publicados. Célula inteira: poti3 (829398) bate a 3 casas
  (held-out 0.9325), **não bit-exato** (scores max |Δ| 0.10); draco6 (CPU antiga) diverge
  ~0.01 em AUC. Causa: treino clean-vs-FGSM separável (train acc 1.0) → solução LBFGS
  fracamente determinada; scores dependem de BLAS/CPU. Teste no nó original tupi1:
  job **829397** na fila.
- **P1 passo 3**: seed 42 pronto (x, z, ‖Δx‖ 6 layers). Seeds 44, 46 em tupi (4090 = original):
  array **829403** na fila (fidelity automática vs `disp/` arquivado). Seeds 43, 45 originais
  em **cidia (2080 Ti), reservado p/ outro usuário até 2026-10-12** — não submetidos.
- [ ] **Decisão Breno**: seeds 43/45 — esperar cidia (≥ 2026-10-13, reproduz o run
      multiseed) ou regenerar em outra GPU (novas realizações de noise/dropout; SAEs
      arquivados continuam valendo p/ clean ≈ idêntico)?
- [ ] **Decisão Breno (antes do freeze do P1)**: (a) com banda IQR por layer, seed 42 tem
      mlp_0 "insufficient" nas 4 famílias e mlp_3 em 3/4 → no máximo 4 layers avaliáveis
      no critério "≥ 4/6"; (b) SAE health seed 42: só mlp_10 passa (FVE < 0.9 em
      mlp_0/3/6/9; dead 0.366 em mlp_11) — pesa na escolha x vs z; (c) scores dependem
      do hardware de CPU (~1e-4 AUC entre poti3 e tupi1-publicado; ~1e-2 em draco6) —
      fixar a classe de nó dos runs confirmatórios?
- [ ] Conferir jobs 829397 (calib tupi1) e 829403 (seeds 44/46) quando rodarem.
- [ ] git push pendente: commits desta sessão (363860a … HEAD) — Breno (guardrail 1).

### 2026-10-07 (tarde) — rebase sobre origin/main (ce1bb7b, 3460b34 do Breno)
- Commits da sessão rebaseados: 26e23e1→363860a, d20dd41→a4faa11, 6ef7e53→dff8545, b33764a→0455df7, caf4a10→fa48ac7. Código idêntico (diff vazio fora de JOURNAL_V3.md); único conflito: linha "Pending for Breno" da entrada do calibration cell no Log — mantida a versão do Breno + nova entrada do Log anexada.
- Jobs 829397 / 829403 (na fila) foram submetidos com SOURCE_SHA pré-rebase (objetos ainda existem no reflog; mesmo código). Ao arquivar, citar o SHA equivalente pós-rebase.
- [ ] P1 agora está FROZEN (3460b34; x e z confirmatórios). O driver libera células não-calibração. Antes de rodar o confirmatório: decidir mlp_0/mlp_3 com n insuficiente na banda IQR e z com SAE health falhando em 5/6 camadas (seed 42) — Breno.
- [ ] git push (363860a … HEAD) — Breno.
- Decisão Breno (2026-10-07): ajustes de detector (P1 confirmatório e reprodução do calibration cell) rodam **pinados em poti3** (`sbatch --nodelist=poti3`). A geração/regeneração de dados continua no modelo de GPU do run de referência (42 → poti, 44/46 → tupi, 43/45 → cidia).
- SAE health, todos os seeds (`sae_health.json`, outcome-blind): mlp_10 passa em 5/5 seeds; mlp_11 dead > 0.30 em 42/44/45 (0.366/0.349/0.311), ok em 43/46; mlp_0/3/6/9 FVE 0.69–0.79 < 0.9 em 5/5 seeds (mlp_0 também dead 0.38–0.45).
- [ ] Emenda pré-resultado ao P1 congelado (tratamento de células insuficientes e de `z` com SAE reprovado) — Breno decide e recongela.
- [x] Emenda pré-resultado ao P1 aprovada pelo Breno e colada abaixo da linha Freeze do P1 em JOURNAL_V3.md (2026-10-07). Driver ainda NÃO implementa (i)–(iii) (agregação por seed, invalid-SAE, gate z só em mlp_10) — próximo passo de código, antes de rodar o confirmatório.
- [x] Job 829397 (calib em tupi1) cancelado a pedido do Breno (referência = poti3).
- Seeds 44/46 regenerados em tupi2 (RTX 4090; array 829403): ‖Δx‖ @ mlp_10 bit-exato vs arquivo multiseed nas 5 famílias (`outputs/runs/seed{44,46}/regen_fidelity.json`); alinhamento ok.
- Job **829461** (p1-confirm, poti3, CPU, SHA 42855e5): calibration sanity + células seeds 42/44/46 × 6 camadas × {x,z} + agregação. Gate fica "not reached" até seeds 43/45 (cidia, a partir de 2026-10-13); resubmeter depois com `SEEDS="43 45"` (células prontas são puladas).
- [x] Job 829461 COMPLETED (poti3, 47 min): 36 células (seeds 42/44/46), sanity ok; gate "not reached" (faltam 43/45). Resultados em `experiments/2026-10-07_p1-single-detector/outputs/confirm/`; entrada no Log do JOURNAL_V3.
- [ ] Plots do P1 (heatmap, seeds, score grid, alarm) — implementar quando 43/45 entrarem.
- [ ] Breno: AUC de noise em x fica abaixo de 0.5 (0.26–0.40); a regra congelada chama de "no-premium" (CI hi ≤ 0.60). Só sinalizado.

### 2026-10-19 — P7 (APGD-CE, ε=0.004) — piloto
- Breno escolheu (2026-10-19): papel (a) "ataque mais forte, mesma conclusão?"; só APGD-CE; só ε=0.004; dois braços (L2 = "mesmo orçamento", Δx = "deslocamento igual").
- Commit local `aa958b7`: `attacks/apgd.py` (APGD-CE L∞, saída = iterado de máx. CE, nunca o clean) + `tests/test_apgd.py` (7 ok) + `name: apgd` em generate_attacks + `config/attack/apgd_eps_0004.yaml` + scaffold `experiments/2026-10-19_apgd-p7/`.
- Jobs: **832381** smoke (MAX_BATCHES=2, poti) → **832382** piloto seed 42 (afterok, poti). Outcome-blind: ASR/flips, L2/L∞, ‖Δx‖ × 6 camadas, timings. Sem detector.
- [ ] Breno, antes do freeze do P7: (1) blur no teto da busca no braço Δx (alargar limites a priori ou tirar o blur); (2) regra do gate (proposta: regra do multiseed E1, gap mean±2std vs 0.05); (3) orçamento GPU do run de 5 seeds (estimativa 7–8 GPU-h, a re-estimar pelo piloto).
- [ ] git push (aa958b7 …) — Breno.
- [x] 832381 (smoke) e 832382 (piloto) COMPLETED em poti4 (RTX 4070), ~23 min. `outputs/pilot/seed42/pilot_metrics.json`: ASR 1.000; L∞ ok; L2 6.027 (razão 0.879 vs 6.853) → braço L2 reusa benignos H2-v2; ‖Δx‖@mlp_10 2.738 (razão 1.373 vs 1.994) → braço Δx recalibra. Mesmas fontes que E1 seed 42 (bit-exato).
- [ ] Breno: com alvo Δx = 2.738 o blur (teto 1.78 no E1) não casa nos limites atuais — ponto (1) do freeze agora é bloqueante para o braço Δx.
- Breno OK (2026-10-19): blur opção A (kernel 21, σ ≤ 16) com fallback C (`unmatched`, fora do max do gate) definido antes; regra do gate = multiseed E1 (gap mean±2std vs 0.05), 4 células (L2/Δx × x/z @ mlp_10).
- Job **832408** (p7-calib, poti, SHA 3bdbdfa): calibração do braço Δx para o ‖Δx‖ do APGD (384 imgs seed 42) → `experiments/2026-10-19_apgd-p7/outputs/calib/`. `calibrate_dx.py` do E1 generalizado in place (flags aditivas; defaults = E1).
- [x] 832408 COMPLETED (poti4, ~8 min): alvo APGD 2.697 (384 imgs); noise/blur/jpeg/dropout razões 1.00/1.00/1.05/1.00, todas dentro de ±20% (blur σ 6.03 com kernel 21). Fallback não acionado. Acurácia do classificador: clean 0.958, noise 0.885, blur 0.802, jpeg 0.810, dropout 0.880 (`outputs/calib/dx_calibration.json`).
- [ ] Breno: confirmar redação dos ramos A–D do P7 (JOURNAL_V3 §8b).
- Commit `5418fc2`: pipeline confirmatório do P7 — `sbatch/seeds.sh` (GPU, 1 task/seed, 2 braços em 2 passes de ativações), `p7_detect.py` (CPU poti3, grouped CV §4, retomável, mlp_10 primeiro), `p7_aggregate.py` (tolerância por seed, gap, regra E1, ramo), `p7_gate.py` + `tests/test_p7_gate.py` (15 ok). Validado em fixture sintética (scratchpad).
- Smoke: **832417** (GPU, seed 42, MAX_BATCHES=3) → **832418** (detect, poti3, afterok).
- [ ] Breno: operacionalização do ramo B escolhida pelo agente — "premium nas 2 células L2 (x e z) E no-premium nas 2 células Δx"; padrões mistos (ex.: L2 x premium, L2 z ambíguo) caem em D. Confirmar junto com a redação A–D.
- [x] 832417 (smoke GPU) COMPLETED em cidia (2080 Ti): alinhamento 9/9, labels ok nos 2 braços, L∞ ok. APGD 80 s/batch na 2080 Ti (vs 26 s/batch na 4070) → array restrito a tupi,poti, walltime 2h.
- Breno confirmou o ramo B (2026-10-19): premium nas 2 células L2 e no-premium nas 2 células Δx; mistos → D.
- Array **832420** (p7-seeds, tupi,poti, SHA 5418fc2): seeds 42–46, estágio GPU. Estimativa ~2.5–3 GPU-h. Detect completo (poti3) submetido depois do smoke de detect (832418).
- [x] Array 832420 COMPLETED (5/5, todas em RTX 4070/poti, 30–33 min/seed, **2.58 GPU-h**). Sanidade por seed (outcome-blind): alinhamento clean 9/9, labels ok nos 2 braços, L∞ ok, 0 imagens sem perturbação, ASR 1.0; tolerância ok em todas as seeds e famílias (L2: razões 1.12–1.15 vs APGD; Δx @ mlp_10: 0.96–1.05).
- [ ] Smoke do detect 832418 PENDING: poti3 inteiro alocado a outro usuário (cpu=16/16). Pinagem em poti3 é decisão do Breno (2026-10-07) — aguardando; não desviado para outro nó.

### 2026-10-20 — P7 detect
- [x] Smoke do detect 832418 COMPLETED (poti3, 2026-10-20 09:04): 120 linhas, agregação ok (células "not reached 1/5", esperado), sanidade ok. AUCs do smoke (n=96) não são citáveis.
- Job **832541** (p7-detect, poti3, CPU, SHA 5418fc2): detector completo, seeds 42–46 × 2 braços × 6 camadas × {x,z}, mlp_10 primeiro; depois agregação → `outputs/metrics.json`, `outputs/p7_cells.csv`.
- Gate do P7 (mlp_10, 5 seeds) completo no p7_auc.csv; agregação rodada no login node (leitura leve) → `outputs/metrics.json`: **ramo B** (L2 x/z premium; Δx x/z no-premium). Entrada no Log do JOURNAL_V3 (2026-10-20).
- 832541 não termina as camadas exploratórias em 4h (~434 ajustes restantes, 45–120 s cada no poti3 compartilhado) → job de retomada **832575** (afterany:832541, poti3, 16h; pula linhas prontas, reagrega no fim).
- [ ] Breno: leitura do ramo B com os orientadores. Sinalizado (não lido): no braço Δx o max-benigno está no teto (AUC ≥ 0.999).
- [x] 832541 TIMEOUT (esperado) em 386/600 → retomada 832575 COMPLETED (poti3, 600/600 + agregação). Gate inalterado (ramo B). Camadas exploratórias registradas no README e no Log do JOURNAL_V3 (só x; z invalid-SAE fora da mlp_10).
- [ ] git push (aa958b7 … HEAD) — Breno.

### 2026-10-27 — P8 (draft do Breno, 3f5e93e) — passo 1
- Implementado (permitido antes do freeze): `apgd_attack(objective=...)` com saída por sucesso (último iterado que satisfaz; senão máx-loss), `apgd_ce_attack` vira wrapper — **bit-exato vs SHA 5418fc2 (P7)**; `attacks/adaptive.py` `ProbeObjective` (CE − λ·logit, sucesso = rótulo errado ∧ s < τ; x e z); `register_activation_hooks(detach=False)` opt-in (default inalterado). Testes: `tests/test_apgd_adaptive.py` (9), total 31 ok.
- [ ] Breno: pontos de revisão do draft do P8 antes do freeze (ver sessão 2026-10-27): custo 11 GPU-h > 4; regra de falha usa ε exploratórios; definição do "conjunto adaptativo" com união sobre λ; cos θ (w/σ); arm de origem dos reps do probe.
- Emenda pré-resultado do P8 escrita (Breno 2026-10-27: 1c por célula; λ sequencial + estratificação; cos θ w/σ + baseline P7; reps P7 + equivalência de folds; Square em toda célula com falha) — commit 4530193.
- P8 piloto: commit b2b2a09. Jobs **833624** (smoke, MAX_BATCHES=2, poti) → **833625** (piloto seed 42, afterok, poti, ≤5h). Sanidade apenas; regra de reuso da seed 42 escrita no README antes do run.
- [x] Smoke 833624 FALHOU no guard de labels (batch 0) antes de qualquer resultado; piloto 833625 cancelado (DependencyNeverSatisfied). Causas: (1) construir o SAE entre load_model e a iteração consumia RNG e mudava a permutação do loader; (2) faltava o mapeamento duplo por sorted(glob) (collect_activations renumera + reduce_acts reordena) entre batch e posição nos reps — verificado 50/50 batches por label (seed 42, CPU no draco2). Fix 8ac02a6.
- Jobs **833627** (smoke) → **833628** (piloto seed 42, afterok).
- Snapshot 2026-10-27 (pedido do Breno): smoke 833627 RUNNING (poti4), piloto 833628 PENDING (afterok). Logs e outputs pequenos do smoke 833624 (falho) e parciais do 833627 commitados; feats.pt/probes_*.pt gitignored. Revisão de código do P8 delegada a subagente (só relatório, sem edição).
- Breno (2026-10-27): rodar o experimento enquanto a revisão do subagente corre. Seeds 43–46, ε=0.004, células x e z, SHA 8ac02a6 (mesmo do piloto 833628), poti (RTX 4070), STAGE=runs → `outputs/runs/seed4X/`. Jobs: 833631 833632 833633 833634. Orçamento 11 GPU-h confirmado. Sanidade dessas seeds roda depois com `p8_pilot_summary.py` (CPU, sem ler resultado). Se a revisão exigir mudança de código, estes runs e o piloto são refeitos (regra de reuso do README).
- Revisão do código do P8 (subagente, HEAD 1df7528): **nenhum defeito sério**; jobs 833628 e 833631–833634 não precisam ser refeitos. Achados baixos: (1) `success_flag_disagreements` compara duas reavaliações no_grad, não o sucesso interno do APGD (docstring errada; efeito só em casos-limite, a favor do detector); (2) `sanity_ok` não aplica limiar às diferenças de features/score nem copia a saúde do SAE; (3) imagens clean-incorretas entram no conjunto de diagnóstico com iterado não adversarial; (4) testes fracos da regra "último iterado" e falta teste de regressão bit-exato.
- [ ] Breno, antes do resultado: (a) diagnósticos (‖Δx‖, cos θ, probe re-treinado, transferência) filtram `clean_correct`? (b) ASR_adapt pela coluna `success` (reavaliação no lote cheio) ou `lam_success`? (c) correções em scripts de análise/sanidade e testes (sem tocar o código do ataque) contam como "mudança de código" para a regra de reuso da seed 42?

### 2026-10-28 — P8 gate
- [x] 833628, 833631–833634 COMPLETED (RTX 4070, ~7.7 GPU-h). Sanidade ok nas 5 seeds e 2 células. `success` ≡ `lam_success>0` em todas as imagens → decisão (b) não muda nada.
- Gate ε=0.004 (`experiments/2026-10-27_p8-adaptive/outputs/metrics.json`): x ASR_adapt 0.774 ± 0.010, z 0.730 ± 0.017 → **evasão nas duas células**; sem escalada. Ramo A vs A′ depende do diagnóstico (ii) (probe re-treinado), ainda não rodado.
- [ ] Breno: (a) filtro `clean_correct` nos diagnósticos; (c) escopo da regra de reuso para correções de scripts de análise.
- Breno (2026-10-28): decisão (a) — diagnósticos do P8 (‖Δx‖, cos θ, probe re-treinado, transferência) usam só imagens `clean_correct`; mesmo filtro na baseline APGD-CE do P7. Tomada antes de rodar qualquer diagnóstico.
- Breno (2026-10-28), decisão (c): a regra de reuso vale só para o código que gera dados (apgd.py, adaptive.py, hooks.py, p8_attack.py, p8_probes.py, seed.sh). Aplicadas as correções da revisão sem tocar nesses arquivos de geração (só docstring no p8_attack): limiares fixos + saúde do SAE no `p8_pilot_summary.py` (5/5 seeds continuam ok), teste de regressão bit-exato contra fixture do SHA 5418fc2, teste da regra "último iterado".
- Breno (2026-10-28): emenda (vi) do P8 — ramo A′ se a AUC média (5 seeds) do probe re-treinado ≤ 0.6, A se > 0.6, por célula (barra do A5.4). Escrita antes de rodar o diagnóstico (ii).
- P8 diagnósticos (CPU, sessão claude-dev): probe re-treinado AUC x 0.991, z 0.998 → **ramo A nas duas células**. Detalhes no Log do JOURNAL_V3 (2026-10-28) e no README do P8.
- [ ] Breno: leitura do ramo A com orientadores; transferência P1 nas seeds 43/45 depende dos reps P1 (cidia).
- [ ] git push (544c616 … HEAD) — Breno.
- P8 exploratória (Breno 2026-10-28): decomposição Δs = ‖w/σ‖·‖Δf‖·cos θ → `outputs/diag/score_decomposition.json` + 5 colunas no `diag_per_example.csv`. Sinalizado: em z, w/σ concentrado em latentes quase constantes (σ ~1e-5).

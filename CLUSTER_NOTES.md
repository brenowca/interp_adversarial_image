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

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

- [ ] `git push` dos commits locais — agente não pushuga (CLAUDE.md guardrail 1).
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

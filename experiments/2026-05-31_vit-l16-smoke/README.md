# vit-l16-smoke

**Criado em**: 2026-05-31T14:18:02-03:00
**Por**: bwsrdcarvalho em PCAD/UFRGS
**Código base**: branch `main` @ `8b6dcb3a6b4317da33ddcb074631f074a74afbdb` de `~/repos/interp_adversarial_image`

## Hipótese / Pergunta

**Não é experimento científico — é hedge de plumbing**. Pré-condição pra rodar o D3.b ViT-Large (6-8 GPU-h). Smoke valida:

1. O branch `vit_l16` em `load_model` realmente carrega o modelo do torchvision.
2. O pipeline (generate_attacks → collect_activations → train_sae → train_detector → evaluate) aceita as ativações de 1024-dim (vs 768 do ViT-B) sem crash.
3. FGSM backward em ViT-L cabe na memória do RTX 4090 (24GB) no batch_size ajustado.
4. Os nomes de layer `encoder.layers.encoder_layer_{22,23}.mlp` realmente existem no modelo.

**Não valida** (intencional, por economia):
- Métricas têm significado científico — head linear-probe é random init (FGSM treina sobre ruído, per SMOKE_PLAYBOOK §2.3 [real]). O AUC produzido será sem sentido por design.
- batch_size=32 do ViT-B/16. O smoke usa batch_size=8 pra margem em ViT-L.

## Setup

- Modelo: ViT-L/16 IN-1k (torchvision) com head linear `nn.Linear(1024, 10)` **random init** (sem finetuned_head_ckpt)
- Dataset: CIFAR-10 (já baixado no source repo)
- Ataque: FGSM-L∞, ε=0.012
- Camadas alvo: `encoder.layers.encoder_layer_22.mlp`, `encoder.layers.encoder_layer_23.mlp` (últimas duas — análogo a mlp_10+11 no ViT-B/16)
- SAE: vanilla `config/sae/default.yaml`
- Detector: logistic
- **MAX_BATCHES=2** (smoke)
- **batch_size=8** (override de 32 pra segurança em ViT-L)

## Como rodar

```bash
sbatch ~/repos/interp_adversarial_image/experiments/2026-05-31_vit-l16-smoke/sbatch/job.sh
```

## Resultados

Job `790788` COMPLETED em **1:35 wall** (em `tupi3`, 4090). Todas as 5 etapas passaram.

| Stage | Tempo | Pass/Fail |
|---|---|---|
| pre-flight `load_model(vit_l16)` + download weights | 46s | ✅ |
| 1. generate_attacks (FGSM backward em ViT-L, batch=8) | 19s | ✅ (sem OOM) |
| 2. collect_activations (1024-dim em vez de 768) | 11s | ✅ |
| 3. train_sae (sobre ativações 1024-dim) | 4s | ✅ |
| 4. train_detector | 4s | ✅ |
| 5. evaluate_detector | 3s | ✅ |

**Metrics (sem significado por design — head random):**
```json
{"roc_auc": 0.564, "pr_auc": 0.814, "accuracy": 0.778}
```

**SAE health (referência, não gate — head random produz ativações ruidosas):**
```
recon_mse=0.009464  baseline=0.03146  FVE=0.699  L0=338.4  dead=7.6%
```

## Próximo passo

Smoke OK → ViT-L desbloqueado. Plano:
1. Adicionar `adv_interp.cli.finetune_head_vit_l` (parallel a `finetune_head` mas pra `vit_l_16`) — escolhido option (2) do trade-off de mudança no projeto.
2. Treinar linear-probe head ViT-L sobre CIFAR-10 (~20-30 min em 4090).
3. Adicionar `finetuned_head_ckpt: outputs/checkpoints/vit_l16_cifar10.pt` em `vit_l16.yaml`.
4. Rodar versão "real" do D3.b ViT-Large com MAX_BATCHES=50.

## Notas

- Tupi entrou em RUNNING em 6 min após submit (esperava mais).
- FGSM backward em ViT-L com batch=8 ficou bem dentro dos 24GB do 4090. Pra MAX_BATCHES=50 talvez dê pra subir batch_size pra 16 ou 32 — testar.
- Convention "experiments dentro do source repo, código via SHA worktree" continua funcionando, mesmo com modificação de código entre experimentos (commit `8b6dcb3` adicionou suporte ao vit_l16; smoke roda contra exatamente esse SHA).

## Notas

<!-- A preencher. -->

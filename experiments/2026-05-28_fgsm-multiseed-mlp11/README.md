# fgsm-multiseed-mlp11

**Criado em**: 2026-05-28T11:35:36-03:00
**Por**: bwsrdcarvalho em PCAD/UFRGS
**Código base**: branch `main` @ `b31c9c48ea65a05ee27584eb3f6c0d79c9fc0b50` de `~/repos/interp_adversarial_image`

## Hipótese / Pergunta

D3.b — A variância do resultado negativo das Fases 0-3 (H1∧H2 falsificadas) é > erro de medida entre sementes? Se sim, single-seed estava no nível do ruído; se não, falsificação é robusta.

## Setup

Variação mínima sobre o pipeline das Fases 0-3 — só seed muda.

- Modelo: ViT-B/16 IN-1k + linear probe head CIFAR-10 (val_acc 0.9520, ckpt em `~/repos/interp_adversarial_image/outputs/checkpoints/vit_b16_cifar10.pt`)
- Dataset: CIFAR-10
- Ataque: FGSM-L∞, ε=0.012 (anchor matched-L2)
- Camada alvo: encoder_layer_11.mlp **só** (Fases 0-3 usavam 10 e 11; D3.b focada em mlp_11)
- SAE: vanilla `config/sae/default.yaml`, treinado clean-only
- Detector: logistic regression sobre latents do SAE
- Mudança principal: **5 sementes** (42, 43, 44, 45, 46) em vez de 1

## Como rodar

```bash
# 1. Editar params.yaml conforme necessário (revisar seeds, walltime, partition)
# 2. Decidir snapshot vs symlink de code/ — ver TODO em .experiment-meta.json
# 3. Submeter array job (5 tasks, 1 por seed):
#    use a skill `slurm-submit-ml` neste experimento
```

## Resultados

Array job `788987` concluído 2026-05-28 14:28-14:59 (~32 min total wall, 5 tasks serial no `cidia`). Todos exit 0.

| Seed | AUC    | PR-AUC | acc    | L0    | FVE   | dead | Elapsed |
|------|--------|--------|--------|-------|-------|------|---------|
| 42   | 0.6361 | 0.857  | 0.778  | 129.5 | 0.937 | 3.3% | 7:38    |
| 43   | 0.6514 | 0.870  | 0.778  | 132.1 | 0.938 | 3.1% | 4:25    |
| 44   | 0.6596 | 0.877  | 0.778  | 140.5 | 0.939 | 3.5% | 6:19    |
| 45   | 0.6709 | 0.882  | 0.778  | 135.6 | 0.938 | 4.7% | 5:24    |
| 46   | 0.6291 | 0.852  | 0.778  | 139.9 | 0.937 | 3.9% | 6:47    |

**Agregado (5 seeds):**

| Métrica | mean   | std    | min    | max    | var       |
|---------|--------|--------|--------|--------|-----------|
| AUC     | 0.6494 | 0.0170 | 0.6291 | 0.6709 | 2.90×10⁻⁴ |
| PR-AUC  | 0.8674 | 0.0130 | 0.852  | 0.882  | —         |
| acc     | 0.7778 | 0      | —      | —      | —         |

**SAE health gates (todos passaram em todas as seeds):**
- L0 < latent_dim*0.2 = 204.8: ✅ (range 129.5–140.5)
- FVE > 0.9: ✅ (range 0.937–0.939)
- dead features < 30%: ✅ (range 3.1%–4.7%)

**Fontes do SAE auditáveis (todas as seeds):**
```
Training SAE on activations from ['clean'] (mode=clean_only). Excluded parents: ['fgsm', 'stego']
```

**Para o gate D3.b** (interpretação fica com o Breno + orientadores):
- O gate da H1 falsificada nas Fases 0-3 era `var(AUC) < 10⁻³` ao longo do sweep de ε. Aqui medimos var(AUC) **across seeds** = 2.90×10⁻⁴.
- Resultados arquivados em `outputs/runs/eval_seed{42,43,44,45,46}/metrics.json`.
- Artefatos por seed: `attacks/`, `activations/`, `sae/` em `outputs/runs/*_seed{N}/` (~8 GB/seed, 41 GB total).

## Notas

- Pipeline timing real foi muito mais rápido que estimativa inicial (7-8 min/task vs estimativa de 25-30 min). Stage 1+2 (FGSM + collect_activations) dominam o custo; SAE+detector+eval combinados <30s.
- `cidia` alocou nó inteiro (32 CPUs vs 8 pedidos) — partition policy de exclusive-by-default. Sem impacto funcional.
- Convention "no `code/` dir + git worktree @ SHA" funcionou de primeira: cada task fez `git worktree add` no SHA `ea79f36`, rodou, e cleanup automático via `trap EXIT`. SHA do source repo: `ea79f361b247856d1cb7c65d3d0e38981f31cde8`.
- **2026-05-28, pós-execução**: este dir foi migrado de `~/experiments/2026-05-28_fgsm-multiseed-mlp11/` pra `~/repos/interp_adversarial_image/experiments/2026-05-28_fgsm-multiseed-mlp11/` como parte da consolidação de convenção (experimentos dentro do source repo). Sbatch atualizado com EXPDIR no novo path. Conteúdo idêntico — só endereço mudou.

## Notas

<!-- Surpresas, debugging, decisões em vôo. -->

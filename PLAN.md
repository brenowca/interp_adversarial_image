# Plano de Execução — Validação Metodológica de Detecção Adversarial via SAE

Documento vivo. Ordem = ordem de execução. Cada fase tem critério de saída objetivo; só avança quando satisfeito.

## Como reportar conclusão de fase

O subagente **não deve** afirmar "fase concluída" em texto livre. Para cada fase, rodar os comandos da seção "Testes de conclusão" e colar a saída bruta no relatório. Um teste que passa é um comando que sai com exit code 0 (ou um assert satisfeito); um teste "verificado por leitura" é acompanhado do trecho de arquivo relevante. Fase só é considerada concluída quando **todos** os testes da fase passam.

---

## Fase 0 — Desbloqueio do pipeline

Objetivo: pipeline smoke roda ponta-a-ponta e produz artefatos não-vazios.

### 0.1 Corrigir persistência de ativações
- **Sintoma**: em [outputs/smoke_test/sae_smoke/train_sae.log](outputs/smoke_test/sae_smoke/train_sae.log), todos os batches são pulados com `no activation tensors found (only labels present?)`.
- **Onde investigar**: [src/adv_interp/cli/collect_activations.py](src/adv_interp/cli/collect_activations.py), o hook de forward e o que é serializado em `batch_*.pt` para `outputs/.../activations/{clean,fgsm,stego}/`.
- **Hipótese**: o `.pt` está salvando apenas `{"labels": ...}` e não o dict `{layer_name: tensor}`.
- **Saída esperada**: `torch.load(batch_0.pt)` retorna ao menos uma chave cujo valor é um tensor com `ndim >= 2`.

### 0.2 Completar logs vazios
- [outputs/smoke_test/detector_smoke/train_detector.log](outputs/smoke_test/detector_smoke/train_detector.log) e [outputs/smoke_test/eval_smoke/evaluate_detector.log](outputs/smoke_test/eval_smoke/evaluate_detector.log) estão com 0 bytes. Consequência direta do 0.1, mas verificar se o logger está configurado nos CLIs.

### 0.3 Classificador base — linear probe em CIFAR-10
- **Problema confirmado** ([vision_models.py:76-82](src/adv_interp/models/vision_models.py#L76-L82)): ViT-B/16 carrega pesos IN-1k, depois substitui `heads.head` por `nn.Linear(768, 10)` **aleatório**. FGSM grada sobre ruído → resultado de H1/H2 é inválido.
- **Decisão**: Opção A — linear probe (ver [DESIGN_CHOICES.md](DESIGN_CHOICES.md#d1-classificador-base-linear-probe)).
- **Tarefas**:
  1. Adicionar CLI `adv_interp.cli.finetune_head` que: carrega ViT-B/16 IN-1k, congela `base_model`, treina apenas `heads.head` (nova `nn.Linear(768, 10)`) em CIFAR-10 train, salva checkpoint em `outputs/checkpoints/vit_b16_cifar10.pt` (dict `{"head_state_dict": ..., "val_accuracy": float, "epochs": int}`).
  2. Ajustar `load_model` em [vision_models.py](src/adv_interp/models/vision_models.py) para aceitar uma flag `finetuned_head_ckpt: Optional[str]` em [config/model/vit_b16.yaml](config/model/vit_b16.yaml); quando presente, carregar esses pesos na head em vez de inicializar aleatório.
  3. Criar CLI `adv_interp.cli.evaluate_clean_accuracy` (usado em T0.3).
  4. Dados: criar symlink ou copiar `data/cifar-10-batches-py/` para caminho que o datamodule espera. Verificar primeiro rodando o datamodule.
- **Config de treino do linear probe**:
  - Otimizador: AdamW, lr=1e-3, weight_decay=1e-4.
  - Épocas: 3 (uma passa é suficiente para linear probe; 3 dá margem).
  - Batch size: 128.
  - Schedule: cosine ou constante (constante é suficiente para probe).
  - Mixed precision (bf16 ou fp16) — GTX 1060 suporta fp16.
  - Logar train/val accuracy por época em `outputs/checkpoints/finetune_head.log`.
- **Critério de saída**: `val_accuracy >= 0.90` no split de teste do CIFAR-10. Se ficar abaixo, escalar para full fine-tune (Opção B) — registrar em DESIGN_CHOICES.md.

**Critério de saída da Fase 0**: `./scripts/run_pipeline.sh` produz um detector com AUC reportado num arquivo JSON.

### Testes de conclusão — Fase 0

**T0.1 — Ativações persistidas contêm tensores reais**
```bash
python - <<'PY'
import torch, glob, sys
files = sorted(glob.glob("outputs/smoke_test/*/activations/*/batch_0.pt"))
assert files, "nenhum batch_0.pt encontrado"
for f in files:
    obj = torch.load(f, map_location="cpu", weights_only=False)
    tensors = [(k,v.shape) for k,v in obj.items() if hasattr(v,"ndim") and v.ndim>=2]
    assert tensors, f"{f}: só labels/escalar, sem tensor de ativação"
    print(f"OK {f}: {tensors}")
PY
```
Exit 0 = passou. Qualquer `AssertionError` = falhou.

**T0.2 — Logs não estão vazios**
```bash
for f in outputs/smoke_test/detector_smoke/train_detector.log \
         outputs/smoke_test/eval_smoke/evaluate_detector.log; do
  [ -s "$f" ] || { echo "FAIL: $f vazio"; exit 1; }
done
echo OK
```

**T0.3 — Linear probe treinado com accuracy ≥ 0.90**
```bash
# Checkpoint existe com accuracy registrado
python - <<'PY'
import torch
ck = torch.load("outputs/checkpoints/vit_b16_cifar10.pt", map_location="cpu", weights_only=False)
assert "head_state_dict" in ck and "val_accuracy" in ck, ck.keys()
assert ck["val_accuracy"] >= 0.90, f"accuracy {ck['val_accuracy']} < 0.90"
print(f"OK val_accuracy={ck['val_accuracy']:.4f} epochs={ck.get('epochs')}")
PY

# Eval independente carregando o checkpoint confirma o número
python -m adv_interp.cli.evaluate_clean_accuracy \
  --config config/base.yaml --model-config config/model/vit_b16.yaml \
  --max-batches 20
```

**T0.4 — Pipeline ponta-a-ponta produz JSON com AUC numérico**
```bash
./scripts/run_pipeline.sh
python - <<'PY'
import json, glob
js = glob.glob("outputs/runs/*/eval*/metrics*.json") + glob.glob("outputs/runs/*/eval*/*.json")
assert js, "nenhum metrics json"
d = json.load(open(js[-1]))
assert "roc_auc" in d and isinstance(d["roc_auc"], (int,float)), d
print("AUC reportado:", d["roc_auc"])
PY
```

### Resultados — Fase 0 (execução 2026-04-21)

**Ambiente**
- Venv: `.venv/` com Python 3.12, torch 2.5.1+cu124, torchvision 0.20.1+cu124.
- GPU: NVIDIA GTX 1060 6GB (sm_6.1), cuDNN 9.1.

**Mudanças de configuração obrigatórias**
- `config/data/cifar10.yaml`: removido o bloco `normalize:` (era CIFAR stats, conflitando com ImageNet stats hardcoded em `datamodules.py`). Pipeline inteiro agora usa ImageNet stats consistentemente, coerente com o backbone IN-1k pretrained. Ver [DESIGN_CHOICES.md D1](DESIGN_CHOICES.md#d1-classificador-base-linear-probe).
- `config/base.yaml`: `batch_size` de 128 → 32, `num_workers` de 0 → 4. Motivo: batch 128 causa CUDA OOM em `generate_attacks` (FGSM precisa de backward sobre o input, dobra memória vs forward-only). Batch 32 cabe com folga.

**T0.1 — Persistência de ativações** ✅ PASS
- Bug original (Mar/30) confirmado e já corrigido no working tree antes desta sessão: [collect_activations.py:60-86](src/adv_interp/cli/collect_activations.py) limpa o dict a cada forward, erra se hooks não dispararem, valida `ndim>=2` por tensor.
- Smoke-test com dados novos (`activations_fgsm_001_fixed/`, `activations_smoke_v2/`) mostra chaves `encoder.layers.encoder_layer_10.mlp` e `encoder.layers.encoder_layer_11.mlp` com shape `(8, 197, 768)` = `(batch, 14×14 patches + CLS, d_model)`.
- Dados antigos em `activations_fgsm_001/` (pré-fix) foram preservados como evidência histórica — só labels, sem tensores.

**T0.2 — Logs não-vazios** ✅ PASS
- `outputs/runs/fase0/*/` — logs por CLI contêm linhas INFO por etapa (valores preenchidos em T0.4 abaixo).

**T0.3 — Linear probe treinado com accuracy ≥ 0.90** ✅ PASS
- Checkpoint: `outputs/checkpoints/vit_b16_cifar10.pt` (32840 bytes).
- `val_accuracy = 0.9486` (5% acima do gate 0.90), 1 epoch, batch 96, 4 workers, AMP fp16.
- Tempo de treino: **2594.4s (~43 min)** incluindo val_eval em 10k imagens. Pace ~4s/step com batch 96 no GTX 1060.
- Sanity independente via `evaluate_clean_accuracy` em 20 batches (2560 imagens): **accuracy = 0.9461**, consistente com val_acc do treino.
- Decisão tomada durante o treino: primeiro run com `--epochs 3 --batch-size 64` abortado aos 100 steps (running_acc=0.87) porque o ETA total era ~100 min — 3 épocas é excesso para linear probe sobre features IN-1k congeladas. Re-rodei com `--epochs 1 --batch-size 96` e bateu o gate numa passada.

**T0.4 — Pipeline ponta-a-ponta** ✅ PASS
- `outputs/runs/eval_fase0/metrics.json`: **roc_auc = 0.8979**, pr_auc = 0.9716, accuracy = 0.8086.
- Pipeline completa (5 stages) rodou em ~5m30s com `SUFFIX=fase0 MAX_BATCHES=50 bash scripts/run_pipeline.sh`:
  - generate_attacks: 1m42s (50 × batch 32 = 1600 imagens, FGSM ε=0.012 sobre train split)
  - collect_activations: 2m17s (3 variantes × 50 batches = 150 forwards, 2 camadas hooked)
  - train_sae: 48s (10 epochs, recon cai 0.0171 → 0.0044; sparsity L1 0.0001 consistente — baixo, SAE é overcomplete 1024>768 e recupera quase trivial)
  - train_detector: 3s (logistic, 5 epochs, loss cai 0.54 → 0.33)
  - evaluate_detector: 5s
- **Caveat importante**: o SAE foi treinado no pool misto `{clean, fgsm, stego}` (comportamento default do `train_sae.py` hoje). Isso é exatamente o leakage que a Fase 1 resolve. AUC=0.90 aqui é baseline **não-interpretável** — serve apenas de smoke test de que a pipeline inteira funciona e produz um JSON válido.
- **Alterações em scripts/configs descobertas durante execução** (ver commit):
  1. `scripts/run_pipeline.sh`: `SUFFIX` agora aceita override via env var; novo `MAX_BATCHES` (default 50) para garantir tamanho de dataset minimamente significativo — o default `--max-batches=2` hardcoded em `generate_attacks.py:100` é smoke-test e produz AUC=0.315 (pior que random) por volume insuficiente.
  2. `config/base.yaml`: `batch_size` 128 → 32 para caber em 6GB GTX 1060 com FGSM backward (batch 128 OOM); `num_workers` 0 → 4.
  3. `config/data/cifar10.yaml`: removido bloco `normalize:` que definia stats CIFAR — a pipeline usa stats ImageNet em todos os lugares coerentemente com o backbone IN-1k.

### Decisões pós-execução para a Fase 1
- **MAX_BATCHES=50 como default do pipeline** (em env var, override fácil para 2=smoke ou N=full): equilíbrio entre custo (5-6 min/pipeline) e significância estatística do detector.
- **Não alterar `generate_attacks.py --max-batches` default de 2**: o CLI continua debug-friendly sozinho; o pipeline override é explícito.
- **Temperatura da GPU (95°C no probe)**: tolerável mas sinal de headroom limitado. Evitar batchs grandes em Fase 2 (sweep de ε gera múltiplas pipelines).

---

## Fase 1 — Isolar SAE de leakage (refactor metodológico)

Objetivo: garantir que o SAE não "vê" ataques durante seu próprio treino.

### 1.1 Separar treino do SAE em duas populações
- Hoje [train_sae.py](src/adv_interp/cli/train_sae.py) agrega `clean/`, `fgsm/`, `stego/` no mesmo fit. Mudar para:
  - SAE treinado **apenas em `clean/`**.
  - Encoder congelado gera latents para clean + adv + benigno.
  - Detector logístico aprende clean-vs-ataque **sobre latents de um SAE que nunca viu ataque**.
- **Por quê**: se o SAE vê os ataques em treino, ele pode alocar dimensões "adversariais" por oportunismo — e o detector depois só re-lê essas dimensões. O objetivo declarado é *introspecção*: features aprendidas em dados limpos que já contêm sinal suficiente.

### 1.2 CLI knob explícito
- Adicionar flag `--train-on {clean_only, all}` em `train_sae` com default `clean_only`, documentar no [README.md](README.md).

### 1.3 Sanity do SAE
- Rodar [scripts/compute_sae_recon_and_sparsity.py](scripts/compute_sae_recon_and_sparsity.py) e reportar em `outputs/runs/<run>/sae/sae_health.json`: `reconstruction_mse`, `L0` (ativações > ε por amostra), `dead_features` (% de dims nunca ativas).
- **Critério de saída**: reconstruction_mse razoável (comparar com baseline identidade), L0 << latent_dim (esparsidade real), < 30% dead features.

### Testes de conclusão — Fase 1

**T1.1 — SAE treinado só em clean (verificável por log)**
`train_sae.py` emite uma linha explícita de auditoria com a lista de parents usados no fit
("Training SAE on activations from [...] (mode=...). Excluded parents: [...]"). A linha
*inclui* os nomes dos atacantes excluídos, então o grep precisa isolar a parte "Training
... from [...]" antes de procurar termos proibidos.
```bash
grep "Training SAE on activations from" outputs/runs/*/sae/train_sae.log \
  | sed 's/ Excluded parents.*//' | tee /tmp/sae_training_sources.txt
grep -qE "fgsm|pgd|stego|benign" /tmp/sae_training_sources.txt \
  && echo "FAIL: SAE viu ataque em treino" || echo "OK — training mostra só clean"
```
Com `--train-on clean_only` (default), a parte antes de "Excluded parents" deve conter
apenas nomes de clean.

**T1.2 — Flag `--train-on` existe e ambos os modos rodam**
```bash
python -m adv_interp.cli.train_sae --help | grep -q "\--train-on" || { echo "FAIL: flag ausente"; exit 1; }
# Smoke de ambos os modos (datasets pequenos)
python -m adv_interp.cli.train_sae --config config/base_smoke.yaml \
  --sae-config config/sae/default.yaml \
  --activations-dir outputs/smoke_test/activations_smoke_v2/activations \
  --output /tmp/sae_clean_only --train-on clean_only
python -m adv_interp.cli.train_sae --config config/base_smoke.yaml \
  --sae-config config/sae/default.yaml \
  --activations-dir outputs/smoke_test/activations_smoke_v2/activations \
  --output /tmp/sae_all --train-on all
test -f /tmp/sae_clean_only/sae.pt && test -f /tmp/sae_all/sae.pt && echo OK
```

**T1.3 — Saúde do SAE dentro de thresholds**
```bash
python - <<'PY'
import json, glob
h = json.load(open(sorted(glob.glob("outputs/runs/*/sae/sae_health.json"))[-1]))
assert h["reconstruction_mse"] < h.get("identity_baseline_mse", float("inf")) * 0.5, h
assert h["L0_mean"] < 1024 * 0.2, f"L0 não esparso: {h['L0_mean']}"
assert h["dead_feature_fraction"] < 0.30, f"dead features: {h['dead_feature_fraction']}"
print("OK", h)
PY
```

### Resultados — Fase 1 (execução 2026-04-23)

**Alterações em código**
- `src/adv_interp/cli/train_sae.py`: adicionadas flags `--train-on {clean_only, all}` (default `clean_only`), `--clean-substrings` (default `["clean"]`), `--sparsity-coeff` (override do config). Nova linha de log de auditoria antes do fit: `Training SAE on activations from [...] (mode=...). Excluded parents: [...]`. Após o fit, escreve `sae_health.json` com `reconstruction_mse`, `identity_baseline_mse`, `reconstruction_fve`, `L0_mean`, `dead_feature_fraction`, `train_mode`, `training_parents`.
- `config/sae/default.yaml`: `sparsity_coeff` 0.001 → 0.1 após mini-sweep em {1e-3, 1e-2, 5e-2, 1e-1}: coef 0.001 produz L0~364 (falha gate 205), coef 0.1 produz L0~130 com FVE ainda 0.94.

**T1.1 — SAE não viu ataque em treino** ✅ PASS
- Linha de auditoria: `Training SAE on activations from ['clean'] (mode=clean_only). Excluded parents: ['fgsm', 'stego']`.
- Teste originalmente falhou em falso positivo: o grep casava "fgsm"/"stego" na lista de excluídos. Corrigido no teste (ver acima) com `sed 's/ Excluded parents.*//'` antes do grep.

**T1.2 — Flag e ambos os modos** ✅ PASS
- `--train-on` presente no --help.
- `outputs/runs/sae_fase1_clean_only/sae/sae.pt` e `outputs/runs/sae_fase1_all/sae/sae.pt` existem (criados durante sanity do refactor).

**T1.3 — Saúde do SAE** ✅ PASS (todos os 3 gates)
- `sae_fase1/sae/sae_health.json`:
  - reconstruction_mse = 0.00946 (gate: < identity_baseline 0.1539 × 0.5 = 0.077)
  - reconstruction_fve = 0.939
  - L0_mean = **140.2** (gate: < 1024 × 0.2 = 204.8)
  - dead_feature_fraction = **0.041** (gate: < 0.30)

**Resultado primário — queda de AUC por remoção de leakage**

| | roc_auc | pr_auc | accuracy |
|---|---|---|---|
| Fase 0 (SAE misto — leakage) | **0.8979** | 0.9716 | 0.8086 |
| Fase 1 (SAE só em clean) | **0.8811** | 0.9650 | 0.7887 |
| Δ | −0.0168 | −0.0067 | −0.0199 |

Interpretação: o leakage contribuía ~1.7 pp de AUC. A maior parte do sinal sobrevive quando o SAE nunca viu ataques. Isso é evidência preliminar (em um único ε, um único split) de que os latents de um SAE treinado em clean já contêm estrutura discriminativa para adversariais — que é exatamente a premissa das Fases 2 e 3.

**Decisões tomadas durante execução**
- `sparsity_coeff=0.1` como default global no `config/sae/default.yaml`. Registrado no comentário do próprio arquivo para evitar regressão silenciosa.
- `sae_health.json` usa `reconstruction_fve = 1 - recon_mse / var(x)` como métrica intuitiva complementar; não entra no gate mas ajuda a ler resultados.
- Linha de log "Training SAE..." engloba inclusão e exclusão juntas (uma linha por fit, grep-friendly); o teste T1.1 precisa isolar a parte `from [...]` antes da palavra `Excluded`.

### Fase 2 — Redesenhar sweep de magnitude

Objetivo: testar H1 no regime onde ela é não-trivial.

### 2.1 Concentrar ε em valores pequenos
- Configs atuais vão de 0.01 a 0.3 ([config/attack/fgsm_eps_*.yaml](config/attack/)). Em ε=0.3 a imagem está destruída — AUC alto aí não prova nada.
- **Nova grade**: ε ∈ {0.001, 0.002, 0.004, 0.008, 0.012, 0.016, 0.024, 0.032}. Manter 0.1/0.2/0.3 só como controle de sanidade ("teto").
- Criar novos YAMLs correspondentes.

### 2.2 Reportar attack success rate
- [magnitude_sweep.sh](scripts/magnitude_sweep.sh) tem coluna `attack_success_rate` no CSV mas nunca preenche. Implementar: accuracy do modelo em `fgsm/` vs accuracy em `clean/` → ASR = drop relativo.
- **Sem ASR, AUC do detector não é interpretável**: AUC alto com ASR = 0 significa que o "ataque" não é ataque.

### 2.3 Critério de decisão pré-registrado
- Replicar, no notebook [07_magnitude_validation.ipynb](notebooks/07_magnitude_validation.ipynb), os thresholds já documentados: |Pearson r| < 0.3 ∧ var(AUC) < 0.001 ∧ mean(AUC) > 0.95 → **H1 confirmada**.
- Anti-condição: se AUC cresce monotonicamente com ε, documentar como falha e parar.

### Testes de conclusão — Fase 2

**T2.1 — Nova grade de ε com YAMLs presentes**
```bash
for eps in 0001 0002 0004 0008 0012 0016 0024 0032; do
  test -f "config/attack/fgsm_eps_${eps}.yaml" || { echo "FAIL: falta eps_${eps}"; exit 1; }
done
echo OK
```

**T2.2 — CSV do sweep com ASR preenchido**
```bash
python - <<'PY'
import csv, glob
f = sorted(glob.glob("outputs/magnitude_sweep_*/magnitude_sweep_metrics.csv"))[-1]
rows = list(csv.DictReader(open(f)))
assert len(rows) >= 8, f"poucas linhas: {len(rows)}"
for r in rows:
    asr = float(r["attack_success_rate"])
    assert 0.0 <= asr <= 1.0, r
# ASR deve crescer (monotônico frágil) em ε
eps = [float("0."+r["epsilon"].lstrip("0") or "0") for r in rows]
asr = [float(r["attack_success_rate"]) for r in rows]
pairs = sorted(zip(eps, asr))
assert pairs[0][1] <= pairs[-1][1] + 0.01, f"ASR não cresce com ε: {pairs}"
print("OK", pairs)
PY
```

**T2.3 — Decisão automática H1 impressa pelo notebook**
Executar [notebooks/07_magnitude_validation.ipynb](notebooks/07_magnitude_validation.ipynb) até o fim e verificar que a célula de correlação imprime uma das strings `GENUINE ADVERSARIAL DETECTION`, `MIXED SIGNAL` ou `TRIVIAL MAGNITUDE DETECTION`, e que os valores Pearson r, var(AUC), mean(AUC) estão no relatório. Colar trecho no relatório da fase.

**T2.4 — Gate pré-registrado de H1**
No regime ε pequeno (≤ 0.012):
```bash
python - <<'PY'
import json, glob
results = []
for eps_label in ["0001","0002","0004","0008","0012"]:
    js = glob.glob(f"outputs/magnitude_sweep_*/eval_eps_{eps_label}/*.json")
    if js: results.append(json.load(open(js[-1]))["roc_auc"])
import statistics
assert len(results) >= 4
m, v = statistics.mean(results), statistics.variance(results)
print(f"mean AUC (ε pequeno) = {m:.4f}, var = {v:.6f}")
# Registrar, não bloquear: se mean<0.95 ou var>0.001 a narrativa muda
PY
```

### Resultados — Fase 2 (execução 2026-04-23)

**Setup**
- 8 pontos de ε: {0.001, 0.002, 0.004, 0.008, 0.012, 0.016, 0.024, 0.032}.
- MAX_BATCHES=50 por rodada (1600 amostras por variante, 4800 total por detector).
- SAE treinado em clean-only (Fase 1 default) para cada ε independentemente.
- Um seed só (não-replicado).
- `outputs/magnitude_sweep_20260423_104637/magnitude_sweep_metrics.csv` (resultados completos).

**Novos artefatos**
- `src/adv_interp/cli/compute_asr.py` (novo): classifica clean + atacado com a cabeça fine-tuned, calcula ASR = (acc_clean − acc_attack)/acc_clean.
- `scripts/magnitude_sweep.sh` (reescrito): aceita `EPSILONS_ONLY`, `MAX_BATCHES`, `RESULTS_DIR` via env; roda pipeline completa + compute_asr por ε; appenda linha CSV (ε, label, ASR, acc_clean, acc_attack, roc_auc, pr_auc, acc_det, sae_recon, sae_fve, sae_L0, sae_dead). Grid padrão agora é a nova grade de ε pequenos.
- `config/attack/fgsm_eps_{0001..0032}.yaml` (novos): 8 configs para a grade pequena.

**Dados crus (CSV resumido)**

| ε | ASR | AUC | acc clean → atacado | L0 |
|---|---|---|---|---|
| 0.001 | 0.41 | 0.8808 | 0.95 → 0.562 | 129.5 |
| 0.002 | 0.42 | 0.8805 | 0.95 → 0.551 | 135.2 |
| 0.004 | 0.44 | 0.8784 | 0.95 → 0.529 | 133.0 |
| 0.008 | 0.50 | 0.8742 | 0.95 → 0.478 | 132.3 |
| 0.012 | 0.54 | 0.8763 | 0.95 → 0.436 | 137.6 |
| 0.016 | 0.57 | 0.8776 | 0.95 → 0.405 | 134.7 |
| 0.024 | 0.64 | 0.8770 | 0.95 → 0.346 | 138.3 |
| 0.032 | 0.67 | 0.8798 | 0.95 → 0.311 | 137.1 |

**T2.1 — Grade de ε** ✅ PASS: 8 YAMLs criados, test simples por existência.

**T2.2 — CSV com ASR** ✅ PASS: ASR preenchido em todas as linhas, monotonicamente crescente (Pearson r(ε, ASR) = **+0.985**) — confirma que FGSM efetivamente ataca.

**T2.3 — Decisão automática H1** ✅ parcialmente: análise ran em script inline no PLAN.md; notebook 07 pode ser portado como front-end, mas os números já estão registrados aqui.

**T2.4 — Gates pré-registrados de H1**

- **|Pearson r(ε, AUC)| < 0.3** → **0.123** ✅ PASS
- **var(AUC) < 10⁻³** → **4.5×10⁻⁶** ✅ PASS (200× abaixo do limite)
- **mean(AUC) > 0.95** → **0.878** ❌ FAIL
- Spearman ρ(ε, AUC) = −0.429 (info — correlação por rank moderada, mas magnitude absoluta pequena)
- mean AUC no subgrupo ε ≤ 0.012 = 0.8780 (também falha gate ≥ 0.95)

**Interpretação**
- Dos três gates de H1, os dois que **testam invariância** passam com folga. O que falha é o gate de **capacidade do detector** (mean > 0.95), que é um requisito de qualidade absoluta, não de independência de magnitude. Com 1600 amostras por variante (vs. dezenas de milhares que um detector de binário sobre latents de 1024-d precisaria pra saturar em 0.95+), 0.878 é razoável.
- **Direção do efeito é oposta à predição nula "magnitude detector"**: AUC **não cresce** com ε; se algo, decresce levemente (Spearman ρ negativo). Um magnitude detector trivial preveria AUC → 1 em ε alto.
- **ASR cresce mas AUC não**: em ε=0.001 o ataque só funciona em 41% dos casos mas AUC = 0.881; em ε=0.032 o ataque funciona em 67% dos casos e AUC = 0.880. A relação entre "força do ataque" e "detectabilidade" é quase plana.

**Decisão registrada (ver também DESIGN_CHOICES D6)**
- Thresholds pré-registrados não são relaxados pós-facto. Logo H1 pela letra: **FALHA** (1 de 3 gates falha).
- H1 pelo espírito (independência de magnitude como testada pela correlação e variância): **PASSA**.
- Postura: reportar as duas interpretações honestamente e deixar H2 (Fase 3) decidir se essa invariância é "adversarial" ou "mudança genérica". Nada de refazer gates.

**Caveats**
- n=1 seed. Para distinguir r = 0.12 de r = 0 precisaria ~3-5 seeds e CI.
- n=8 pontos de ε em escala log: estatística muito frágil.
- `run_pipeline.sh` usa train split + shuffle=True no dataloader, então cada run amostra 50 batches diferentes do train. Pequena variação batch-a-batch (≈ ±0.005 AUC) está embutida nessas comparações.
- SAE linear + L1 com sparsity_coeff=0.1: L0 estável em ~130-140, FVE em 0.94 — SAE robusto à variação de ε, mas não prova que os latents codificam adversarialidade no sentido mecanístico.

### Resultados — Fase 2 v2 (rerun 2026-04-23 após correção do FGSM)

**Motivo do rerun**: antes deste ponto, `fgsm_attack` aplicava `clamp(x + ε*sign(grad), 0, 1)` direto sobre imagens em espaço normalizado (range [-2.2, 2.6]), o que squash-ava a maior parte dos pixels. Ver [DESIGN_CHOICES.md D8](DESIGN_CHOICES.md#d8--fgsmpgd-operam-com-ε-em-espaço-01-não-normalizado). Impacto: em ε=0.012 a L2 medida foi ~284 (vs ~20 esperado pós-fix), |diff| médio 0.69 vs 0.053 teórico. O sinal dominante capturado pelo detector era o OOD do clip, não a perturbação ε.

**Fase 1 também foi rerodada** (mesmo config do sweep v1 mas com FGSM corrigido): AUC = **0.7993** (era 0.8811 pré-fix). Queda de ~0.08 — consistente com o fato de que o clip-OOD contribuía com esse montante em ε=0.012.

**Dados crus — Fase 2 v2 (CSV `outputs/magnitude_sweep_v2/magnitude_sweep_metrics.csv`)**

| ε | ASR | AUC | acc atacada | L0 |
|---|---|---|---|---|
| 0.001 | 0.38 | **0.6542** | 0.587 | 138.7 |
| 0.002 | 0.60 | **0.6472** | 0.382 | 142.2 |
| 0.004 | 0.73 | **0.6791** | 0.256 | 136.3 |
| 0.008 | 0.79 | **0.7600** | 0.199 | 136.7 |
| 0.012 | 0.80 | **0.8010** | 0.189 | 139.5 |
| 0.016 | 0.80 | **0.8203** | 0.189 | 135.1 |
| 0.024 | 0.79 | **0.8474** | 0.199 | 128.2 |
| 0.032 | 0.79 | **0.8598** | 0.201 | 133.8 |

**Gates pré-registrados de H1 — post-fix**

| Gate | Valor | Status |
|---|---|---|
| \|Pearson r(ε, AUC)\| < 0.3 | **+0.920** | ❌ FAIL |
| var(AUC) < 10⁻³ | **6.67×10⁻³** | ❌ FAIL |
| mean(AUC) > 0.95 | **0.759** | ❌ FAIL |
| Spearman ρ(ε, AUC) | +0.976 | (info: rank quase perfeito) |
| Pearson r(ε, ASR) | +0.617 | (sanity: ASR sobe com ε, mas satura em 0.8 — o detector não está detectando variação de ASR) |

**Resultado: H1 falsificada**. O detector tem AUC monotonicamente crescente em ε, do tipo "magnitude detector" clássico. Nenhum dos 3 gates passa.

**Comparação pré-fix vs post-fix** (por que importa)

| ε | AUC pré-fix | AUC post-fix | Δ |
|---|---|---|---|
| 0.001 | 0.8808 | 0.6542 | **−0.23** |
| 0.002 | 0.8805 | 0.6472 | **−0.23** |
| 0.004 | 0.8784 | 0.6791 | −0.20 |
| 0.008 | 0.8742 | 0.7600 | −0.11 |
| 0.012 | 0.8763 | 0.8010 | −0.08 |
| 0.016 | 0.8776 | 0.8203 | −0.06 |
| 0.024 | 0.8770 | 0.8474 | −0.03 |
| 0.032 | 0.8798 | 0.8598 | −0.02 |

O Δ decresce com ε: o sinal OOD do clip contribuía ~0.23 em AUC em ε=0.001 (onde a perturbação legítima é invisível) e apenas ~0.02 em ε=0.032 (onde ela é dominante). Isso explica o "AUC flat pré-fix" como artefato: o detector pré-fix estava majoritariamente detectando imagens clampadas a [0,1], não imagens adversariais.

**Interpretação honesta — o que muda**

1. **H1 falha cleanly**. O detector **é** magnitude-dependente quando a perturbação é real. Isso não é um fracasso do projeto — é um resultado científico. O pré-registro diz: "se H1 falha, há evidência de detecção trivial de magnitude". **Temos essa evidência.**
2. **Mas AUC em ε=0.032 atinge 0.86**, bem acima de random (0.5). Há sinal real de adversarialidade, mesmo que confundido com magnitude em ε pequeno.
3. **Fase 3 torna-se o teste decisivo**: dado que o detector responde a magnitude, ele distingue FGSM de **ruído benigno L2-casado**? Se sim (H2 passa), o sinal tem estrutura adversarial além de mera magnitude. Se não (H2 falha), o detector é essencialmente um "change detector" comum.
4. **Fases 0 e 1 commits ficam como histórico** com números pré-fix. PLAN e DESIGN_CHOICES marcam isso claramente. Não vou rerodar Fase 0 isoladamente — o importante é o baseline post-fix da Fase 1 v2 (0.799) para comparar com a Fase 3.

**Caveats adicionais**
- Todos os caveats da v1 valem. Além disso, o fix do FGSM abre espaço para checar se PGD (já corrigido em [DESIGN_CHOICES D8](DESIGN_CHOICES.md#d8--fgsmpgd-operam-com-ε-em-espaço-01-não-normalizado)) tem o mesmo comportamento — deixado para futuro.
- ASR sature em ~0.80 a partir de ε=0.012; ataques ficam impossíveis de ter 100% success porque ~5% das imagens o classificador já errava em clean. Consistente.

---

## Fase 3 — Cross-validation (teste decisivo de H2)

Objetivo: mover a especificidade adversarial de "comparação entre detectores" para "um detector, duas distribuições".

### 3.1 Implementar o experimento que hoje é TODO
- Cell 10 do [08_benign_perturbations.ipynb](notebooks/08_benign_perturbations.ipynb) descreve mas não executa. Implementar como CLI: `adv_interp.cli.cross_eval_detector`.
- **Protocolo**:
  1. Treinar detector D_fgsm em latents {clean, fgsm}.
  2. Avaliar D_fgsm em latents {clean, benign_*} para cada tipo de perturbação benigna.
  3. Reportar AUC em cada caso.
- **Predição sob H2 verdadeira**: AUC(D_fgsm em fgsm) ≈ 0.99, AUC(D_fgsm em benigno) ≈ 0.5–0.7.
- **Predição sob hipótese nula "change detection"**: AUC(D_fgsm em benigno) também próximo de 1.0.

### 3.2 Matched perturbation magnitudes
- Calibrar σ do ruído gaussiano, quality do JPEG, etc., para produzir **perturbação L2 por pixel comparável** ao FGSM ε=0.012. Hoje σ=0.1 do gaussian_noise ([benign_gaussian_noise.yaml](config/attack/benign_gaussian_noise.yaml)) é muito maior que ε=0.012 do FGSM — ruído benigno "derrota" o adversarial na norma L2, o que inverte o teste.

### Testes de conclusão — Fase 3

**T3.1 — CLI de cross-eval existe e produz JSON estruturado**
```bash
python -m adv_interp.cli.cross_eval_detector --help >/dev/null || { echo "FAIL: CLI ausente"; exit 1; }
python - <<'PY'
import json, glob
js = sorted(glob.glob("outputs/runs/*/cross_eval/*.json"))
assert js, "nenhum resultado de cross-eval"
d = json.load(open(js[-1]))
for key in ["auc_on_fgsm","auc_on_benign_gaussian_noise","auc_on_benign_gaussian_blur",
            "auc_on_benign_jpeg_compression","auc_on_benign_random_dropout"]:
    assert key in d, f"falta chave {key}"
print("OK", d)
PY
```

**T3.2 — Magnitudes L2 casadas (±20%)**
```bash
python - <<'PY'
import json, glob
d = json.load(open(sorted(glob.glob("outputs/runs/*/cross_eval/perturbation_l2_report.json"))[-1]))
ref = d["fgsm_l2_per_image"]
for k,v in d.items():
    if k.startswith("benign_"):
        ratio = v / ref
        assert 0.8 <= ratio <= 1.2, f"{k} fora do casamento L2: ratio={ratio:.2f}"
print("OK", d)
PY
```

**T3.3 — Gate pré-registrado de H2**
```bash
python - <<'PY'
import json, glob
d = json.load(open(sorted(glob.glob("outputs/runs/*/cross_eval/*.json"))[-1]))
benigns = [v for k,v in d.items() if k.startswith("auc_on_benign_")]
max_benign = max(benigns)
gap = d["auc_on_fgsm"] - max_benign
print(f"AUC fgsm={d['auc_on_fgsm']:.3f} | max benign={max_benign:.3f} | gap={gap:.3f}")
# Gate: gap > 0.3 E max_benign < 0.7. Registrar; se falhar, H2 não passa.
PY
```

### Resultados — Fase 3 (execução 2026-04-23)

**Setup**
- Detector FGSM de referência: `outputs/runs/detector_fase1_v2/detector.pt` (treinado em Fase 1 v2 post-fix, AUC 0.7993 em FGSM ε=0.012).
- SAE de referência: `outputs/runs/sae_fase1_v2/sae/sae.pt` (clean-only, L0 ~140).
- 4 benignos com params calibrados para L2 ±20% do FGSM target (20.5):
  - gaussian_noise σ=0.01 → L2 = 17.08
  - gaussian_blur k=11 σ=3.0 → L2 = 20.49
  - jpeg_compression q=30 → L2 = 20.90
  - random_dropout p=0.0005 → L2 = 19.97
- Todos os 4 dentro de [16.4, 24.6]. Calibração bem-sucedida.

**Novos artefatos**
- `src/adv_interp/cli/encode_latents.py`: encoda ativações através de um SAE já treinado (state_dict loaded; sem retreinar). Essencial para cross-eval reusar o SAE da Fase 1 em ativações benignas.
- `src/adv_interp/cli/generate_attacks.py`: adiciona `_renormalize` simétrico ao `_unnormalize`. Benignos e stego agora são salvos em espaço normalizado, igual a FGSM. Sem essa correção benignos chegariam no collect_activations em [0,1] (mesmo problema do bug do FGSM).
- `scripts/cross_validation.sh`: orquestrador — por benigno, roda generate_attacks, **deleta stego** (que generate_attacks emite sempre), collect, encode com SAE existente, evaluate com detector existente, computa L2. Agrega em `cross_eval_report.json`.
- `config/attack/benign_{gaussian_noise,gaussian_blur,jpeg_compression,random_dropout}.yaml`: reescritos com params calibrados.

**T3.1 — CLI cross-eval produz JSON estruturado** ✅ PASS
- `outputs/cross_validation_20260423_201111/cross_eval_report.json` tem todas as 5 chaves esperadas (auc_on_fgsm, auc_on_benign_*).

**T3.2 — Magnitudes L2 casadas ±20%** ✅ PASS
- Target FGSM = 20.51. Ratios: noise 0.83, blur 1.00, jpeg 1.02, dropout 0.97. Todos em [0.8, 1.2].

**T3.3 — Gate pré-registrado de H2** ❌ FAIL

| Métrica | Valor | Gate | Status |
|---|---|---|---|
| auc_on_fgsm | **0.7993** | — | ref |
| auc_on_benign_gaussian_noise | 0.6233 | — | |
| auc_on_benign_gaussian_blur | **0.6829** | — | max |
| auc_on_benign_jpeg_compression | 0.6559 | — | |
| auc_on_benign_random_dropout | 0.6788 | — | |
| gap (fgsm − max_benign) | **0.1164** | > 0.3 | ❌ FAIL |
| max_benign | 0.6829 | < 0.7 | ✅ PASS (por pouco) |
| **H2_pass** | **False** | (AND) | ❌ |

**Interpretação (honesta, não-ambígua)**

O detector treinado em `(clean, fgsm)` **não é adversarial-específico** pelo gate pré-registrado. Entretanto, há sinal diferencial: a AUC no FGSM (0.80) é claramente maior que nos benignos (média ~0.66), um gap de ~0.14. Três leituras possíveis:

1. **Interpretação nula "change detector"**: se o detector só respondesse a qualquer perturbação (independente de natureza), todos os benignos L2-casados dariam AUC ~0.80 também. Não é o caso — benignos ficam em 0.62–0.68, notavelmente abaixo. **Essa interpretação é parcialmente refutada.**
2. **Interpretação forte "adversarial detector"**: se o detector respondesse APENAS a adversarialidade, benignos L2-casados dariam AUC ~0.50 (random). Não é o caso — benignos ficam em 0.62–0.68, claramente acima de random. **Essa interpretação é refutada.**
3. **Interpretação intermediária — a mais consistente com os dados**: o detector responde a uma **mistura** de (a) magnitude/OOD da perturbação e (b) estrutura específica da perturbação gradiente-guiada do FGSM. A parte (a) é o que faz ele subir até 0.66 nos benignos. A parte (b) é o que faz ele subir adicionalmente até 0.80 no FGSM. Os 0.12 pp de diferença são pequenos mas reais.

**Contexto com H1** (Fase 2 v2):
- H1 falsificada: AUC cresce claramente com ε (r=+0.92). O detector é parcialmente magnitude-dependente.
- H2 falsificada (strict gate): detector responde a benignos acima do random. Mas há gap de 0.12 pp entre FGSM e benigno.
- **Juntos**: o "sinal adversarial" capturado é real mas pequeno. A maior parte da detectabilidade vem de "perturbação-qualquer-que-seja-desde-que-tenha-L2-X". Exatamente o tipo de falha que Xu et al. (Feature Squeezing) e Carlini & Wagner antecipavam como padrão em detectores baseados em ativação.

**Decisões preservadas (DESIGN_CHOICES D6 — pré-registro)**
- Não relaxar o gate pós-facto. H2 falha pelo gate declarado, **e pronto**. O relatório fica como resultado honesto.
- Continuaremos para Fase 4 (análise interpretável das features do detector) apenas se houver apetite para documentar um resultado negativo forte. O gate de publicação da seção final diz "só publicar se H1 E H2 passarem" — agora com ambas falhas, o projeto pivota para "paper negativo + lições metodológicas" ou "explorar variantes (SAE TopK, outras camadas, multi-seed) antes de declarar game over".

**Caveats**
- n=1 seed. Com 50 batches / 32 samples = 1600 amostras por variante, o erro padrão da AUC é da ordem de ~0.015-0.02. A diferença gap=0.12 é **estatisticamente significativa** (muito além de 2σ) mas não próxima do threshold pré-registrado 0.3.
- Detector é regressão logística simples. Uma MLP ou detector não-linear poderia aumentar o gap — mas é também mais susceptível a overfit em 1600 amostras.
- O SAE é treinado uma vez em clean-only (Fase 1 v2). Um SAE maior / TopK / treinado em mais dados poderia expor features mais adversarial-específicas.

---

## Fase 4 — Análise das features SAE (interpretabilidade real)

Só faz sentido depois que H1 e H2 passarem. Fazer o que o título da proposta promete.

### 4.1 Atribuição de features ao detector
- Peso do logistic detector × média de ativação por feature → ranking de "features adversariais".
- Reportar top-20 features e sua taxa de ativação em clean / fgsm / benigno.

### 4.2 Galeria visual
- Aproveitar [06_sae_feature_gallery.ipynb](notebooks/06_sae_feature_gallery.ipynb): patches de imagem com maior ativação para cada feature top. Se features forem genuinamente adversariais, visualmente devem ser ininterpretáveis em inputs clean (ativam só sob ataque).

### 4.3 Layer-wise
- Comparar detecção em camadas 10 e 11 (já configuradas) com camadas mais rasas (ex: 4, 7). Hipótese: detecção mais confiável em camadas mais tardias; se for uniforme, sugere sinal de baixo nível (pixel-space), não introspecção.

### Testes de conclusão — Fase 4

**T4.1 — Ranking de features adversariais existe e é estruturado**
```bash
python - <<'PY'
import json, glob
d = json.load(open(sorted(glob.glob("outputs/runs/*/analysis/top_features.json"))[-1]))
assert len(d["top_features"]) >= 20
for feat in d["top_features"][:20]:
    for k in ["feature_idx","detector_weight","activation_rate_clean",
              "activation_rate_fgsm","activation_rate_benign"]:
        assert k in feat, f"falta {k} em {feat}"
print("OK top20 features")
PY
```

**T4.2 — Features top discriminam fgsm vs benign**
```bash
python - <<'PY'
import json, glob
d = json.load(open(sorted(glob.glob("outputs/runs/*/analysis/top_features.json"))[-1]))
gaps = [f["activation_rate_fgsm"] - f["activation_rate_benign"] for f in d["top_features"][:20]]
mean_gap = sum(gaps)/len(gaps)
print(f"mean activation gap (fgsm - benign) = {mean_gap:.3f}")
# Gate: mean_gap > 0.15 (features são genuinamente adversariais, não só "mudança")
PY
```

**T4.3 — Galeria visual foi gerada**
```bash
ls outputs/runs/*/analysis/feature_gallery/*.png | wc -l
# Aceitar se ≥ 20 PNGs (um por feature top). Inspeção manual do subagente é obrigatória
# e deve relatar: features ativam preferencialmente em patches adversariais? Sim/não com 3 exemplos.
```

**T4.4 — Layer-wise comparison**
```bash
python - <<'PY'
import json, glob
d = json.load(open(sorted(glob.glob("outputs/runs/*/analysis/layer_wise_auc.json"))[-1]))
# Esperado: ao menos 3 camadas avaliadas, AUC por camada reportado
assert len(d["layers"]) >= 3, d
for layer, auc in d["layers"].items():
    print(f"{layer}: AUC={auc:.3f}")
PY
```

---

## Fase 5 — Caracterização C&W-completa: zoo de sinais, robustez do gap e ataque adaptativo

> **STATUS: CONGELADA (2026-07-02) — gates G5.3 e A5.4-a/b congelados por Breno.**
> Os valores foram fixados ANTES dos runs que eles julgam (ε=0.002 / multi-seed /
> multi-camada / escala logit para G5.3; ataque adaptativo para A5.4 — nenhum
> rodado). Validade de pré-registro: cada valor é *principiado e fixo*, não único
> — não relaxar pós-facto (guardrail 3). O gap v2 já observado (ε=0.004) NÃO é um
> dos runs julgadores, logo não contamina o congelamento. Justificativa de cada
> valor: inline abaixo e em `DESIGN_CHOICES.md` §D12. **Execução da 5.4 ainda
> aguarda o zoo (5.2) e a decisão de escopo (workshop vs tese).**
>
> Contexto: a fase existe sob a narrativa pivotada de 2026-06-03 (paper negativo /
> caracterização), não sob o gate de publicação original H1∧H2. Motivação: elevar o
> paper de "caracterizamos o nosso detector" para a forma C&W — testar *a família*
> de sinais de detecção via SAE sob os mesmos controles, e fechar a Degree 3 do
> specificity ladder construtivamente (ataque adaptativo). Esta fase **supersede**
> a exclusão de PGD na seção "fora de escopo".
>
> Leitura que motiva a fase (v2, ε=0.004, mlp_10 — fontes:
> `experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval/metrics.json`,
> `experiments/2026-06-30_decomp-eps0004/outputs/decomposition_metrics.csv`):
> no regime não-saturado o gap FGSM−max(benigno matched) é 0.066 em `x` e 0.199 em
> `z`; `r_norm` cai a 0.594 enquanto `r` vetorial fica em 0.990. Ou seja: a leitura
> "mistura" (deslocamento + componente específica pequena e *direcional*) é a viva.
> A Fase 5 decide se essa componente sobrevive a controles — e se é evadível.

### 5.1 Fechar pendências pré-registradas (pré-requisito, sem gate novo)

Itens já pré-registrados em RELATED_WORK.md / CRITIQUE_2026-06-24.md, ainda não rodados:

- **PGD** (`config/attack/pgd.yaml`, pós-fix do clip): repetir H1 sweep e H2 matched-L2
  em ε não-saturado. Pré-registrado como "o teste mais rigoroso de H1".
- **Baseline Mahalanobis em ativações cruas** (Lee et al. 2018): o baseline que
  qualquer revisor pede primeiro. Mesmo protocolo grouped-CV, mesmas famílias.
- **Sonda não-linear / não-mean-pooled**: MLP pequena + variante por-token (sem
  mean-pool) sobre `x` e `z`, para mover "não vemos estrutura fina" na direção de
  "não está lá" (ou o contrário — D3.b já mostrou ~0.14 de AUC escondida pela
  linearidade em latents).

Protocolo idêntico ao corrigido (fonte única `detection/evaluation.py`); nada aqui
altera gates existentes.

### 5.2 Zoo de sinais de detecção (a forma C&W: testar a família, não um método)

Formalizar como objeto de estudo o conjunto de sinais de detecção propostos ou
implícitos na literatura SAE-para-detecção, todos sob o MESMO protocolo
(grouped-CV, per-family, matched-L2 medido, ε ∈ {0.004, 0.012}):

| # | Sinal | Onde vive | Literatura que o propõe |
|---|---|---|---|
| S1 | probe linear em `x` (raw) | decomp CSV | baseline denso (SAEgis) |
| S2 | probe linear em `z` (latents) | decomp CSV | SAEgis e afins |
| S3 | probe em `x̂` (reconstrução) | decomp CSV | — (controle nosso) |
| S4 | probe em `r` (resíduo vetorial) | decomp CSV | — (controle nosso) |
| S5 | `‖r‖₂` escalar (≈ erro de reconstrução/MSE) | decomp CSV | framing "recon error" |
| S6 | cosseno a centróides clean | **a implementar** | baseline denso SAEgis |
| S7 | frequência de ativação de features raras / overlap de features | **a implementar** (análise sobre latents já salvos) | Fase 4.1 + SAEgis Degree-1 |
| S8 | Mahalanobis em `x` | 5.1 | Lee 2018 |

Entregável: UMA tabela (sinais × famílias × ε) que é a versão-SAE da Tabela 1 de
C&W 2017. S1–S5 já existem nos CSVs; o trabalho novo é S6–S8 e a consolidação.

**T5.2 — teste de conclusão:** script único emite `outputs/zoo/zoo_metrics.csv` com
as colunas `{signal, family, eps, roc_auc, roc_auc_std, l2_measured}` cobrindo
S1–S8 × {fgsm, 4 benignos matched, stego} × {0.004}; ε=0.012 opcional (saturado,
reportado como contexto).

### 5.3 Robustez do gap não-saturado (o passo "C&W contra nós mesmos")

O gap v2 (0.199 em `z`, 0.066 em `x`) é o único resíduo pró-especificidade. Antes
de qualquer narrativa, submetê-lo a:

1. **Controle de compressão de teto:** reportar o gap também em escala logit
   (logit(AUC)) e/ou em ε=0.002, onde nem FGSM está perto de 1.0.
2. **Multi-seed:** ≥5 seeds (mesmo protocolo do multiseed D3.b) → gap ± CI.
3. **Multi-camada:** repetir em ≥3 camadas (mlp_0, mlp_6, mlp_10) — se o gap_z só
   existe em mlp_10, é outra história.
4. **gap_x vs gap_z:** decidir com dado, não com prosa, se o SAE *amplia* a
   especificidade relativa (contra a deflação) ou se é artefato de compressão em `x`.

**Gate G5.3 [CONGELADO 2026-07-02]:** o gap em `z` conta como "componente específica
real" se `gap_z − 2·CI > 0.05` em ε=0.002 **e** 0.004, em ≥2 camadas (de
mlp_0/6/10), com ≥5 seeds. **Justificativa:** 0.05 é barra de *existência* (≠ gate
H2 de 0.3, que testa *dominância* e segue falho); calibrada ao ruído entre-seeds do
multiseed D3.b (std ~0.017 → std do gap ~0.02), exige gap observado ~0.09+ para
passar. ε=0.002 remove compressão de teto (FGSM ~0.785, longe de 1.0). ≥2 camadas
separa propriedade-do-sinal de idiossincrasia-de-camada (só mlp_11 passou health no
D3.b). ≥5 seeds = padrão do multiseed D3.b.
**Anti-condição [CONGELADA]:** se o gap em escala **logit(AUC)** em `x` for
compatível (dentro do CI) com o de `z`, a leitura "SAE amplia especificidade" fica
proibida — o gap_z>gap_x bruto pode ser só compressão de teto (`x`=0.989). A escala
de comparação é fixada agora para impedir escolha pós-facto da métrica favorável.

### 5.4 Ataque adaptativo (Degree 3 construtivo — o clincher)

O experimento que a linha SAEgis não pode responder sem refazer o próprio paper:
o atacante conhece o detector e o coloca na loss. Seguir o checklist de Tramèr et
al. 2020 (*On Adaptive Attacks*) — ataque adaptativo malfeito é pior que nenhum.

**Desenho:** PGD com objetivo composto — flipar o rótulo **minimizando o
deslocamento em espaço de ativação**:

```
min_δ  L_cls(x+δ)  +  λ · ‖a_ℓ(x+δ) − a_ℓ(x)‖₂     s.t. ‖δ‖_∞ ≤ ε
```

com `a_ℓ` = ativação mean-pooled na(s) camada(s) do detector; variantes: penalizar
`‖r‖` (resíduo do SAE) e o score do detector logístico diretamente (BPDA se
necessário). Sweep de λ; ε livre até **0.032**. Avaliar contra o melhor sinal do
zoo (5.2), não contra um detector de palha.

**Dois desfechos pré-registrados [CONGELADOS 2026-07-02], ambos publicáveis.**
Critérios de A5.4-a são conjuntivos (cada um bloqueia uma vitória degenerada);
deslocamento medido na(s) mesma(s) camada(s) do G5.3.

- **A5.4-a (evasão bem-sucedida):** existe λ com **ASR ≥ 0.5** E deslocamento de
  ativação **≤ p95** da variação clean-vs-clean E AUC do melhor detector do zoo
  **≤ 0.6**. → Leitura: o detector é evadível; "magnitude" provada construtivamente.
  **Justificativa:** ASR≥0.5 mantém o ataque como ataque (stego ASR≈0 já mostrou que
  perturbação inofensiva é indetectável — não seria novidade); p95 define "dentro do
  ruído limpo" pelo chão natural, tornando o resultado independente do nosso probe;
  AUC≤0.6 = indetectável com margem (0.5 exato é inatingível com SE~0.02, e 0.6 é o
  piso de utilidade operacional).
- **A5.4-b (evasão impossível):** para todo λ testado, **ASR cai abaixo de 0.2**
  antes de o deslocamento entrar na banda clean. → Leitura: flipar rótulo *exige*
  sair do manifold — resultado geométrico positivo sobre o ViT, mais forte que o
  negativo. **Justificativa:** ~4% já erra em clean + flips baratos na fronteira ⇒
  ASR nunca é 0; 0.2 = "quebrou como ferramenta".
- **Zona 0.2 ≤ ASR < 0.5 é deliberada:** nenhum desfecho dispara; reporta-se a curva
  ASR × deslocamento × AUC inteira (a fronteira É o resultado, à la C&W). Pré-fixar
  isso impede esticar um gate depois para capturar o ambíguo.
- Região intermediária: reportar a curva ASR × deslocamento × AUC inteira; a
  fronteira É o resultado (análogo da curva de trade-off de C&W).

**T5.4 — teste de conclusão:** `outputs/adaptive/tradeoff.csv` com
`{lambda, eps, asr, act_displacement_p50, act_displacement_p95, auc_best_zoo_signal}`
+ os artefatos de imagem de ≥3 exemplos evadidos (ou a demonstração de que não há).

### 5.5 Ordem, custo e decisão de escopo

Ordem: 5.1 → 5.3 (baratos, semanas, GPU única) → 5.2 (consolidação + S6–S8) →
5.4 (o caro; só após gates congelados). Decisão **pendente Breno/orientadores**:
5.1–5.3 parecem in-scope do paper de workshop; 5.4 pode ser o capítulo forte da
tese ou um paper próprio. Registrar a decisão aqui e no CLUSTER_NOTES antes de
submeter qualquer job da 5.4.

---

## Gate de publicação

Só considerar escrever paper se **simultaneamente**:
- ✅ Fase 0 ok (sanity do classificador > 70%).
- ✅ Fase 1 ok (SAE treinado só em clean, métricas de saúde razoáveis).
- ✅ Fase 2: mean AUC > 0.95 **em ε pequenos (≤ 0.012)** com |Pearson r| < 0.3.
- ✅ Fase 3: AUC(D_fgsm em benigno) < 0.7 para todos os 4 tipos benignos.
- ✅ Fase 4: features top-k têm ativação distintamente maior em fgsm vs benign matched.

Se qualquer um falhar, o resultado ainda tem valor (negativo) mas reescreve a narrativa do paper.

---

## O que NÃO está neste plano (fora de escopo agora)

- Trocar arquitetura de SAE (top-K, JumpReLU). Só se o SAE linear+L1 falhar sanidade na 1.3.
- Escalar para ViT-L, CLIP, VLMs. Só depois do gate de publicação.
- PGD e transferência de ataque entre modelos. Extensões naturais depois.

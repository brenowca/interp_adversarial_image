# Smoke Test Playbook

Checklist executável de sanity checks metodológicos para projetos de ML research. Foco em capturar bugs **silenciosos** — os que não crasham mas contaminam resultados.

## Princípio

Smoke de pipeline ("os componentes se encaixam?") ≠ smoke metodológico ("a coisa medida é a coisa pretendida?"). Este playbook é sobre o segundo.

Regra operacional: **todo invariante que você aceitaria como "sabido" deve ser um assert executável.** Invariantes implícitos são bugs futuros.

Custo típico de um check: milissegundos a segundos. Custo típico de um bug silencioso: horas a semanas.

## Como usar

1. Em projeto novo: copie os checks relevantes para `tests/smoke_methodology.py` (ou equivalente).
2. Adicione um CLI `smoke_check` como pré-requisito de qualquer pipeline que demore > 5 min:
   ```bash
   python -m <pkg>.cli.smoke_check || { echo "smoke failed"; exit 1; }
   ./run_pipeline.sh
   ```
3. Quando encontrar bug novo: **adicione um check aqui antes de seguir**. Anti-regra: não remover checks que pegaram bug real para "limpar" o playbook.
4. Rode o smoke antes de cada experimento "caro" (> 15 min / > 1 GPU-hora).

Cada entrada tem três partes: **invariante** (o que deve ser verdade), **check** (código), **pega** (bug concreto — quando for bug real deste projeto, marcado com [real]).

---

## 1. Data loading

**1.1 — Distribuição dos inputs bate com o que o modelo espera**
```python
batch = next(iter(loader))
x = batch[0] if isinstance(batch, (tuple, list)) else batch["images"]
assert -0.5 < x.mean() < 0.5, f"mean fora do esperado: {x.mean():.3f}"
assert 0.5 < x.std() < 1.5,   f"std fora do esperado: {x.std():.3f}"
assert x.dtype == torch.float32, x.dtype
assert not torch.isnan(x).any() and not torch.isinf(x).any()
```
Pega: stats de normalização inconsistentes entre config e datamodule; inputs em [0,1] nunca normalizados; NaN de decoder corrompido.
[real] Neste projeto: `config/data/cifar10.yaml` tinha stats CIFAR e `datamodules.py` usava stats ImageNet — coexistiram até Fase 0 e só foram unificadas após bug investigativo.

**1.2 — Classes balanceadas (ou desbalanço declarado)**
```python
from collections import Counter
c_train = Counter(int(y) for _, y in train_loader.dataset)
c_val   = Counter(int(y) for _, y in val_loader.dataset)
for k in c_train:
    assert c_val.get(k, 0) > 0, f"classe {k} ausente em val"
# Se quiser balanço estrito:
counts = list(c_train.values())
assert max(counts) / min(counts) < 2.0, f"desbalanço {counts}"
```
Pega: classe ausente em val gera AUC sem sentido; desbalanço não-declarado quebra comparação entre runs.

**1.3 — Splits não se contaminam**
Requer um hash estável do input (checksum do ndarray, img_id explícito). Se só tem índice, declarar seeds.
```python
def fingerprint(x): return hashlib.md5(x.numpy().tobytes()).hexdigest()
train_fp = {fingerprint(x) for x, _ in train_loader.dataset}
val_fp   = {fingerprint(x) for x, _ in val_loader.dataset}
assert train_fp.isdisjoint(val_fp), f"vazamento: {len(train_fp & val_fp)} amostras"
```
Pega: notebook refez split sem seed; augmentation produz duplicata em train+val; mesma imagem em resoluções diferentes.

---

## 2. Model wiring

**2.1 — Congelamento realmente congelado**
```python
for name, p in model.named_parameters():
    expected_trainable = "head" in name or "classifier" in name  # ajuste
    assert p.requires_grad == expected_trainable, f"{name}: requires_grad={p.requires_grad}"
```
Pega: full fine-tune acidental quando se queria linear probe (e vice-versa).

**2.2 — Dtype end-to-end e sem NaN**
```python
x = next(iter(loader))[0][:2].to(device)
with torch.no_grad():
    out = model(x)
assert out.dtype in (torch.float32, torch.float16, torch.bfloat16), out.dtype
assert not torch.isnan(out).any() and not torch.isinf(out).any()
```
Pega: mixed precision com overflow; camada retornando NaN silencioso.

**2.3 — Accuracy do modelo >> random antes de qualquer experimento**
```python
correct = total = 0
for x, y in itertools.islice(val_loader, 10):
    with torch.no_grad():
        pred = model(x.to(device)).argmax(-1).cpu()
    correct += (pred == y).sum().item()
    total   += y.numel()
acc = correct / total
assert acc > 2 / num_classes, f"acc={acc:.3f} ≈ random"
```
Pega: head nunca treinada (inicialização aleatória persistiu); checkpoint corrompido; mismatch de num_classes entre treino e eval.
[real] Neste projeto: ViT-B/16 carregava pesos IN-1k mas `heads.head` era `nn.Linear(768, 10)` aleatório. FGSM gradava sobre ruído. Só foi pego na Fase 0 quando `evaluate_clean_accuracy` deu ~10%.

---

## 3. Perturbações / ataques

**3.1 — L2 da perturbação bate com teoria**
```python
import math
x_adv = attack(model, x_clean, y)
l2 = (x_adv - x_clean).view(x_clean.size(0), -1).norm(dim=1).mean().item()
# FGSM-L∞ no espaço pixel [0,1]: ||δ||_2 ≈ ε·√(C·H·W)
l2_expected = epsilon * math.sqrt(x_clean[0].numel())
ratio = l2 / l2_expected
assert 0.3 < ratio < 1.5, f"L2={l2:.1f} vs teoria {l2_expected:.1f} (ratio={ratio:.2f})"
```
Pega: clip/clamp no espaço errado; ataque no-op; sign flip invertido; ε interpretado na escala errada (pixel vs normalizado).
[real] Neste projeto: L2 medida = 284, L2 teórica = 20.5 em ε=0.012. Bug do clip em espaço normalizado passou por Fases 0, 1 inteiras e só foi pego ao calibrar benignos na Fase 3. Check de 3 linhas teria matado em minutos.

**3.2 — Range dos inputs adversariais ≈ range dos limpos**
```python
assert abs(x_clean.min().item() - x_adv.min().item()) < 0.5, (x_clean.min(), x_adv.min())
assert abs(x_clean.max().item() - x_adv.max().item()) < 0.5, (x_clean.max(), x_adv.max())
```
Pega: ataque retorna imagem em [0,1] quando o resto do pipeline usa espaço normalizado (mesma classe de bug que 3.1, check complementar).

**3.3 — Ataque reduz acurácia (ASR > 0)**
```python
acc_clean = eval_acc(model, clean_loader)
acc_adv   = eval_acc(model, adv_loader)
assert acc_adv < acc_clean - 0.05, f"ataque ineficaz: {acc_clean:.3f} → {acc_adv:.3f}"
```
Pega: ataque no-op por detach em lugar errado; gradiente zerado por `.eval()` mal colocado; loss sem reduction sem sinal.

**3.4 — ASR cresce com ε (monotonia frágil)**
```python
asrs = [(eps, compute_asr(eps)) for eps in epsilons]
sorted_asrs = sorted(asrs)
assert sorted_asrs[0][1] <= sorted_asrs[-1][1] + 0.05, f"não-monotônico: {sorted_asrs}"
```
Pega: ε interpretado ao contrário; cálculo de ASR com classes trocadas.

---

## 4. Training

**4.1 — Loss cai no primeiro epoch**
```python
losses = []
for batch in itertools.islice(train_loader, 20):
    losses.append(step_fn(batch).item())
assert losses[-1] < losses[0] * 0.95, f"sem aprendizado: {losses[0]:.3f} → {losses[-1]:.3f}"
```
Pega: optimizer sem params; lr = 0; gradiente detached.

**4.2 — Parâmetros realmente atualizam**
```python
p_before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
run_one_step()
for n, p in model.named_parameters():
    if p.requires_grad:
        delta = (p.detach() - p_before[n]).abs().mean().item()
        assert delta > 0, f"{n} não atualizou"
```
Pega: param_group do optimizer vazio; `torch.no_grad()` em volta do step; freeze sobrevivendo mudanças de código.

**4.3 — Fontes do treino auditáveis em log grep-able**
```python
logger.info("Training on sources: %s (mode=%s). Excluded: %s",
            list(train_sources), mode, list(excluded))
```
Teste: `grep "Training on sources" train.log | sed 's/ Excluded.*//' | grep -qE "forbidden_term" && echo FAIL`.
Pega: leakage por mistura de distribuições.
[real] Neste projeto: SAE treinava em `{clean, fgsm, stego}` quando deveria ser `clean` só. Linha de auditoria (adicionada na Fase 1) tornou regressão detectável com grep.

**4.4 — Sem NaN/Inf em loss durante treino**
```python
assert not math.isnan(loss.item()) and not math.isinf(loss.item()), loss
```
Pega: learning rate alto demais; input com NaN propagando silenciosamente; log(0) em cross-entropy mal implementada.

---

## 5. Representações (SAEs, embeddings)

**5.1 — Reconstrução > baseline identidade / zero**
```python
recon = sae(x)
mse_recon = ((recon - x) ** 2).mean().item()
mse_zero  = (x ** 2).mean().item()
assert mse_recon < mse_zero * 0.5, f"SAE pior que predizer zero: {mse_recon} vs {mse_zero}"
```

**5.2 — Esparsidade real (L0 << latent_dim)**
```python
_, z = sae(x, return_latent=True)
l0 = (z.abs() > 1e-6).float().sum(dim=-1).mean().item()
assert l0 < z.size(-1) * 0.2, f"não esparso: L0={l0}/{z.size(-1)}"
```
[real] Neste projeto: `sparsity_coeff=0.001` produzia L0=364 (falha gate 205). Sweep de coef achou 0.1 → L0=140.

**5.3 — Dead features < 30%**
```python
active_per_feat = (z.abs() > 1e-6).any(dim=0).float().mean().item()
assert active_per_feat > 0.7, f"{1-active_per_feat:.0%} features mortas"
```

---

## 6. Evaluator / detector

**6.1 — Balanço de classes no eval**
```python
y_eval = torch.cat([y for _, y in eval_loader])
pos_rate = (y_eval == 1).float().mean().item()
assert 0.3 < pos_rate < 0.7, f"desbalanço extremo: pos={pos_rate:.2f}"
```
Pega: eval contaminado onde uma classe dominou — AUC sem significado.

**6.2 — Determinismo em eval**
```python
torch.manual_seed(0); auc1 = eval_fn()
torch.manual_seed(0); auc2 = eval_fn()
assert abs(auc1 - auc2) < 1e-5, (auc1, auc2)
```
Pega: shuffle=True em loader de eval; dropout não desligado; ordem dos batches introduz variância.

**6.3 — Métrica bate com baseline trivial**
```python
# Random baseline: AUC ≈ 0.5
# All-ones baseline: acc = pos_rate
assert metric > baseline + 0.02, f"métrica={metric} ≈ baseline={baseline}"
```
Pega: métrica implementada invertida; labels trocadas entre positivo e negativo.

---

## 7. Pipeline orchestration

**7.1 — Outputs declarados == outputs consumidos**
```python
expected = {"clean", "adv"}
observed = {p.name for p in attacks_dir.iterdir() if p.is_dir()}
assert observed == expected, f"inesperado: {observed - expected}, ausente: {expected - observed}"
```
Pega: estágio A emite `{clean, adv, side_output}`; estágio B iterava tudo em `attacks/` e `side_output` contaminava silenciosamente.
[real] Neste projeto: `generate_attacks` sempre emitia `stego/` (hardcoded); Fase 3 tinha que `rm -rf stego/` para não contaminar cross-eval.

**7.2 — Logs não vazios**
```python
for log in run_dir.rglob("*.log"):
    assert log.stat().st_size > 0, f"log vazio: {log}"
```

**7.3 — JSON de métricas com schema esperado**
```python
expected_keys = {"roc_auc", "pr_auc", "accuracy"}
d = json.load(open(metrics_json))
assert expected_keys.issubset(d), f"faltando: {expected_keys - d.keys()}"
for k in expected_keys:
    assert isinstance(d[k], (int, float)), f"{k} não é numérico: {d[k]!r}"
```
Pega: upstream começou a emitir `None` quando ASR=0; downstream quebra em runtime depois de 2h.

**7.4 — Artefatos de entrada existem**
```python
for path in [sae_ckpt, detector_ckpt, config_yaml]:
    assert os.path.exists(path), f"faltando: {path}"
```
Pega: script lê artefato de path hardcoded que foi renomeado em outro commit.

---

## 8. Hyperparameter sanity

**8.1 — Defaults que produzem sinal ou crasham (nunca ruído silencioso)**
```python
if max_batches < 10:
    if mode == "smoke":
        logger.warning("max_batches=%d: modo smoke, métricas não confiáveis", max_batches)
    else:
        raise ValueError(f"max_batches={max_batches} < 10 em modo produção")
```
Pega: `max_batches=2` default produz AUC=0.315 (pior que random), lido como "bug misterioso".
[real] Neste projeto: exatamente esse default em `generate_attacks.py`. Forçou-se `MAX_BATCHES=50` em `run_pipeline.sh` como convenção.

**8.2 — Memory fit test antes de run longo**
```python
try:
    x = torch.randn(batch_size, *input_shape, device=device, requires_grad=True)
    out = model(x); out.sum().backward()
    print(f"OK: batch={batch_size} cabe com backward")
except RuntimeError as e:
    if "out of memory" in str(e):
        raise RuntimeError(f"OOM com batch={batch_size}; reduzir antes de pipeline")
    raise
```
Pega: batch definido para forward-only; FGSM/PGD precisam de backward sobre input e dobram memória.
[real] Neste projeto: batch 128 funcionava em forward, OOM em FGSM. Descoberto a 40 min de run.

**8.3 — Hiperparâmetros pós-fit dentro de range plausível**
```python
# Ex para SAE: L0, reconstruction FVE, dead_feature_fraction
# Ex para treino: ||grad|| no último step, sparsity do head
assert 0.5 < health["reconstruction_fve"] < 1.0, health
```
Pega: config certo, implementação errada — métrica cai num range impossível.

---

## 9. Process & observability

**9.1 — Timeout em qualquer run de background**
Run em background sem timeout é run esquecido. Sempre:
```python
subprocess.run(cmd, timeout=7200)  # 2h default; ajustar ao run
```
Ou em shell: `timeout 2h bash scripts/long_run.sh`.

**9.2 — Heartbeat a cada 5 min em runs > 30 min**
```python
if time.time() - last_heartbeat > 300:
    logger.info("[heartbeat] step=%d loss=%.3f", step, loss)
    last_heartbeat = time.time()
```
Pega: "silencioso" e "travado" são indistinguíveis sem heartbeat. Causa 90% do stress em runs overnight.

**9.3 — Monitor filters agnósticos a idioma**
Ao filtrar logs de erro por string, não assuma locale inglês. Prefira:
- Exit code != 0.
- Stderr não-vazio.
- Marcadores estruturais (timestamps, níveis `ERROR`/`WARN`).

Pega: filtro casava "Permission denied" e subagente rodando em locale pt_BR retornou "Permissão negada"; processo travou em prompt sem detecção.
[real] Neste projeto: agente rodou **por um dia** sem update porque monitor só olhava "Permission denied" em inglês.

**9.4 — Status pings periódicos ao usuário**
Em runs longos autônomos (> 1h), imprimir status a cada 30 min mesmo que não haja mudança: "ainda rodando, step X, sem erros". Silêncio prolongado é problema, não virtude.

---

## 10. Meta: quando adicionar check novo

Quando um bug real é encontrado, a pergunta não é "como evitar cometer de novo" (sempre se esquece) — é **"qual assert barato teria pegado antes?"**. Exemplo de fluxo:

1. Bug descoberto (ex: L2 errada por 14×).
2. Identificar o invariante violado ("L2 da perturbação ≤ ε·√(CHW) + margem").
3. Escrever o assert no playbook sob a seção pertinente (3.1 acima).
4. Rodar o assert contra outros projetos onde o mesmo invariante deveria valer — com sorte, achar bugs latentes.

Checks que pegaram bugs reais **nunca** são removidos do playbook. Mesmo que pareçam "óbvios" retroativamente, a oficialidade do óbvio é produto de tê-los escrito uma vez.

---

## Extração para módulo Python

Quando o playbook crescer o suficiente, os checks deste documento viram funções em `pkg/smoke/`:

```python
# pkg/smoke/attack_checks.py
def check_perturbation_l2(attack_fn, clean_batch, epsilon, tol=(0.3, 1.5)):
    x_adv = attack_fn(clean_batch)
    l2 = (x_adv - clean_batch).view(clean_batch.size(0), -1).norm(dim=1).mean().item()
    l2_expected = epsilon * math.sqrt(clean_batch[0].numel())
    ratio = l2 / l2_expected
    assert tol[0] < ratio < tol[1], f"L2={l2:.1f} teoria={l2_expected:.1f} ratio={ratio:.2f}"
    return {"l2_observed": l2, "l2_expected": l2_expected, "ratio": ratio}
```

E um `smoke_check` CLI compõe os checks do projeto: cada um lê seus artefatos, emite dict de diagnóstico, grava JSON agregado.

Este playbook markdown é o ponto de entrada humano; o módulo Python é a forma executável. Mantenha os dois sincronizados: quando adicionar função no módulo, adicionar seção aqui; quando adicionar seção aqui, abrir issue para a função.

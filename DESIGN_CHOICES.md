# Design Choices

Registro vivo das decisões de projeto, suas alternativas, motivação, e gatilhos de revisão. Cada entrada tem data e condição sob a qual deve ser revisitada.

Convenção: ordena-se pela ordem em que a decisão surgiu. Se uma decisão for substituída, **não apagar** — adicionar uma entrada `Dn-bis` com o motivo da mudança e link para a anterior.

---

## D1 — Classificador base: linear probe

**Data**: 2026-04-21
**Status**: adotada (a ser implementada na Fase 0.3)

### Decisão
Treinar um **linear probe** (cabeça `nn.Linear(768, 10)` sobre features de ViT-B/16 IN-1k **congeladas**) como classificador base para CIFAR-10. Checkpoint salvo em `outputs/checkpoints/vit_b16_cifar10.pt` e carregado via flag `finetuned_head_ckpt` no config do modelo.

### Alternativas consideradas
- **B — Full fine-tune** do ViT em CIFAR-10 (backbone destravado).
- **C — Checkpoint HF pronto** (ex: `aaraki/vit-base-patch16-224-in21k-finetuned-cifar10`).
- **D — Trocar dataset para ImageNet-10** (backbone IN-1k já é válido).

### Motivação
O bug atual é que [vision_models.py:76-82](src/adv_interp/models/vision_models.py#L76-L82) substitui a cabeça por `nn.Linear(768, 10)` **aleatória**. Gradientes de FGSM vêm dessa cabeça aleatória — o "ataque" vira ruído pseudo-estruturado, sem sinal semântico de classificação. Isso **invalida** qualquer resultado de H1/H2.

Entre as opções:
- A é o menor delta: ~50 LOC de CLI novo, ~5-10 min de compute na GTX 1060, zero mudança em hooks/layer-names/configs. Linear probe com features IN-1k em CIFAR-10 historicamente chega a 93-96% acc — suficiente para FGSM ter sinal semântico.
- B dá accuracy maior (98-99%) mas custa 20-40 min e introduz hiperparâmetros (LR schedule, mixed precision) que podem virar fonte de variância em experimentos futuros.
- C elimina o compute mas requer refator em 4 lugares (carregador de modelo, naming de layers — HF usa `vit.encoder.layer.N.{intermediate,output}`, sem módulo único `mlp` —, hooks, normalização). Cada ponto é um foco de bug sutil no sistema onde os experimentos moram.
- D muda o dataset: aceitável, mas CIFAR-10 é mais padrão em literatura de detecção adversarial; e os dados CIFAR-10 já estão baixados localmente.

### Trade-offs aceitos
- Perdemos ~3-5 pontos de accuracy vs full fine-tune.
- Aceitamos que features do backbone são IN-1k, não CIFAR-specific. Isso é **aceitável** porque o objeto de estudo é *adversarialidade em features*, não *otimização de accuracy*.

### Gatilhos de revisão
- **Revisar para B** se `val_accuracy < 0.90` após 3 épocas de probe.
- **Revisar para C** se ao longo do projeto aparecer necessidade de comparabilidade com trabalhos baseados em HF checkpoints.
- **Revisar para D** se aparecer uma crítica metodológica sobre ViT-B/16 ser sub-ótimo em CIFAR (tamanho de imagem 224 vs 32 nativo).

---

## D2 — SAE treinado apenas em ativações limpas

**Data**: 2026-04-21
**Status**: adotada (a ser implementada na Fase 1)

### Decisão
O Sparse Autoencoder é treinado **exclusivamente** sobre ativações de imagens limpas. Encoder congelado produz latents para clean + adversarial + benigno, e o detector logístico aprende separação clean-vs-ataque **sobre esses latents**. Flag `--train-on clean_only` no CLI `train_sae`, default.

### Alternativas consideradas
- Treinar SAE no pool agregado `{clean, fgsm, stego, benigno}` (comportamento atual em [train_sae.py](src/adv_interp/cli/train_sae.py)).
- Treinar dois SAEs em paralelo, um por população, e comparar.

### Motivação
O enunciado do projeto é *introspecção adversarial*: descobrir se existem features aprendidas naturalmente pelo modelo em dados limpos que já distinguem ativações adversariais. Se o SAE treina no pool misto, ele pode alocar dimensões "oportunistas" para ataques vistos em treino — o detector depois re-lê essas dimensões e reporta AUC alto, mas o resultado é **circular** (treinamos para distinguir, depois distinguimos).

Um SAE treinado só em clean testa a hipótese correta: "um dicionário esparso aprendido em clean já expõe adversarialidade nos latents", com zero leakage por construção.

### Trade-offs aceitos
- O SAE pode reconstruir ativações adversariais **mal** (fora da distribuição de treino). Isso **é interessante por si só** — reconstrução ruim é um sinal e será reportada em `sae_health.json`.
- Menos dados de treino (só clean). Em CIFAR-10 com 50k imagens × 2 camadas × ~197 tokens isso ainda dá ~20M vetores de ativação, ordens de magnitude além do necessário para um SAE de dim 1024.

### Gatilhos de revisão
- Se `dead_feature_fraction > 0.30` mesmo após ajustes, considerar SAE Top-K ou JumpReLU (isso é separado de D2).
- Se a Fase 2 passar mas Fase 3 (cross-eval) falhar, **não** voltar para SAE no pool misto — isso mascararia o problema. Investigar camadas, feature importance, arquitetura do detector primeiro.

---

## D3 — Sweep de ε concentrado em valores pequenos

**Data**: 2026-04-21
**Status**: adotada (a ser implementada na Fase 2)

### Decisão
Nova grade de FGSM ε: **{0.001, 0.002, 0.004, 0.008, 0.012, 0.016, 0.024, 0.032}**. Os valores antigos {0.1, 0.2, 0.3} ficam como *controles de sanidade* ("teto"), não como núcleo do teste de H1.

### Alternativas consideradas
- Manter a grade atual {0.01, 0.03, 0.05, 0.1, 0.2, 0.3}.
- Sweep log-uniforme em [0.001, 0.1].

### Motivação
Em ε = 0.3 a imagem está visivelmente destruída. Qualquer detector — inclusive um classificador linear de pixels — atinge AUC > 0.99. AUC alto em ε = 0.3 não prova nada sobre H1 (independência de magnitude); só prova que "imagem muito diferente é diferente".

H1 é não-trivial precisamente no regime ε ∈ [0.001, 0.016], onde: (i) a imagem é perceptualmente indistinguível, (ii) attack success rate varia bastante entre magnitudes, e (iii) a pergunta "o detector pega adversarialidade ou magnitude?" tem conteúdo empírico.

### Trade-offs aceitos
- Mais configs YAML para manter (8 em vez de 6).
- Grade mais densa na região pequena = mais runs. Mitigado pelo fato de FGSM ser barato.

### Gatilhos de revisão
- Se ASR ≈ 0 para toda a grade, subir o limite inferior (ex: [0.004, 0.064]).
- Se ASR ≈ 1 para toda a grade, descer (ex: [0.0005, 0.016]).

---

## D4 — Cross-validation como teste decisivo de H2

**Data**: 2026-04-21
**Status**: adotada (a ser implementada na Fase 3)

### Decisão
H2 (especificidade adversarial) é testada via **um único detector** treinado em latents {clean, fgsm}, avaliado em {clean, benign_*} para cada perturbação benigna. Métrica primária: `auc_on_fgsm - max(auc_on_benign_*)`.

### Alternativas consideradas
- Design atual (comparação de AUCs entre detectores independentes: um treinado em fgsm, outros em cada benigno — [benign_perturbations.sh](scripts/benign_perturbations.sh)).

### Motivação
Comparação entre detectores independentes é confundida pelo fato de cada detector vê distribuições diferentes em treino. Um detector treinado em "clean vs gaussian_noise" aprende um problema diferente de um detector treinado em "clean vs fgsm". Comparar AUCs dos dois não testa especificidade — testa solvability de cada tarefa separada.

Cross-validation (um detector, várias distribuições de teste) isola a pergunta certa: "as features que um detector usa para pegar FGSM generalizam para outras mudanças, ou são específicas?". Se o mesmo detector tem AUC 0.99 em FGSM e AUC 0.55 em blur, H2 passa fortemente.

### Trade-offs aceitos
- Requer uma CLI nova (`cross_eval_detector`).
- Menor simetria visual no output (não é uma tabela `detector × ataque`).

### Gatilhos de revisão
- Se matched L2 (ver D5) for impossível para algum tipo benigno (ex: dropout não tem um σ análogo), reportar a perturbação com caveat e não contar no gate.

---

## D5 — Perturbações benignas com magnitude L2 casada

**Data**: 2026-04-21
**Status**: adotada (a ser implementada na Fase 3)

### Decisão
Calibrar σ do ruído gaussiano, intensidade do blur, quality do JPEG, e p do dropout para produzir **L2 médio por imagem dentro de ±20%** da L2 média do FGSM ε=0.012. Relatório em `perturbation_l2_report.json`.

### Alternativas consideradas
- Parâmetros atuais: σ=0.1, blur kernel=5 σ=1.0, JPEG q=50, dropout p=0.1.
- Casar norma L∞ em vez de L2 (mais próximo do FGSM L∞).

### Motivação
Hoje σ=0.1 do ruído gaussiano produz L2 por pixel ≈ 0.1, enquanto FGSM ε=0.012 produz L2 por pixel ≤ 0.012. O ruído benigno tem **~10× mais magnitude** — e ainda esperamos que o detector o classifique como *não-adversarial*. Isso inverte o teste: se o detector ignora o benigno, pode ser apenas porque não responde a *nenhuma* mudança grande. Não prova nada sobre especificidade.

Casar L2 torna o teste fair: "dado um orçamento L2 comparável, o detector prefere FGSM a blur?".

L2 foi escolhido sobre L∞ porque FGSM é otimizado em L∞ mas é avaliado em L2 na literatura de detecção, e L2 é mais interpretável para perturbações benignas (gaussian noise, blur, dropout têm L∞ arbitrária mas L2 controlada).

### Trade-offs aceitos
- Dropout com p pequeno (exigido pelo casamento L2) pode ficar visualmente imperceptível e ser um teste fraco. Se L2 matched exigir p < 0.01, reportar e pular esse tipo.
- JPEG quality não é linear em L2; calibração será por busca binária, não fórmula fechada.

### Gatilhos de revisão
- Se qualquer benigno ficar com AUC muito baixo (< 0.6) mesmo em L2 casado, considerar que a perturbação é trivialmente detectável e isso vira informação útil, não problema.

---

## D6 — Critérios de decisão pré-registrados

**Data**: 2026-04-21
**Status**: adotada (já presente em notebooks 07/08)

### Decisão
Thresholds numéricos para "H1 passa" e "H2 passa" são **declarados no [PLAN.md](PLAN.md) e nos notebooks antes de rodar os experimentos**. Não alterar thresholds após ver resultados.

- H1 passa se: |Pearson r(ε, AUC)| < 0.3 ∧ var(AUC) < 0.001 ∧ mean(AUC) > 0.95, **no regime ε pequeno** (≤ 0.012).
- H2 passa se: `auc_on_fgsm - max(auc_on_benign_*) > 0.3` ∧ `max(auc_on_benign_*) < 0.7`.

### Motivação
Sem pré-registro, é trivial p-hackear thresholds após ver os resultados ("vamos considerar gap > 0.2 suficiente"). Isso corrói credibilidade. Threshold pré-registrado transforma o experimento em teste real: falhar é um resultado publicável, não um prompt para ajustar o critério.

### Trade-offs aceitos
- Se o resultado ficar na zona cinzenta (ex: gap = 0.25), a conclusão será "inconclusivo/fraco", não "passa". Isso é a postura cientificamente correta mas contraintuitiva para quem quer "publicar um paper com evidência".

### Gatilhos de revisão
- Thresholds podem ser **relaxados antes** do próximo sweep se houver justificativa técnica registrada (ex: mais camadas avaliadas, baseline externo publicado). **Nunca** depois de ver os números do sweep corrente.

---

## D7 — Dataset: CIFAR-10

**Data**: 2026-04-21
**Status**: adotada

### Decisão
Dataset primário do projeto é CIFAR-10 (10 classes, 50k train / 10k test, redimensionado para 224×224 para alimentar ViT-B/16).

### Alternativas consideradas
- ImageNet-10 (subset de 10 classes do ImageNet).
- ImageNet-1000 completo.

### Motivação
- CIFAR-10 já baixado localmente em `data/cifar-10-batches-py/`.
- Tamanho amigável para iterar rápido na GTX 1060.
- Literatura extensa de detecção adversarial em CIFAR-10 — baseline e comparação trivial.
- 10 classes é fácil de interpretar em galeria de features.

### Trade-offs aceitos
- Upscale de 32×32 para 224×224 introduz blur + baixa densidade de informação por pixel. Aceitável; é a configuração padrão para ViT em CIFAR.
- Features do backbone são IN-1k, não CIFAR-specific. Tratado em D1.

### Gatilhos de revisão
- Se crítica sobre generalização aparecer, adicionar ImageNet-10 como validação secundária (já existe [config/data/imagenet10.yaml](config/data/imagenet10.yaml)).

---

## D8 — FGSM/PGD operam com ε em espaço [0,1] (não normalizado)

**Data**: 2026-04-23
**Status**: adotada (corrigida durante Fase 2)

### Decisão
As rotinas de ataque (`fgsm_attack`, `pgd_attack`) recebem imagens em espaço normalizado ImageNet (como vêm do dataloader), mas **desnormalizam para [0,1]** antes de aplicar a perturbação, clipam em [0,1], e **renormalizam** antes de retornar. ε e step_size são interpretados em unidades do espaço [0,1] (convenção padrão da literatura FGSM/PGD).

### Alternativas consideradas
- **Operar inteiramente em espaço normalizado**: ε seria em unidades "normalizadas" (diferente por canal devido aos std ImageNet distintos), não corresponde à convenção de papers.
- **Pipeline em [0,1] puro** (data loader sem normalize; modelo aplica normalize interno): mudaria demais o código existente.

### Motivação
Bug encontrado na Fase 2: a implementação original aplicava `clamp(x + ε*sign(grad), 0, 1)` **direto sobre imagens normalizadas** (range [-2.2, 2.6]). O clip pra [0,1] squash-ava a maior parte dos pixels, fazendo o "ataque" ser dominado pelo distorção do clip, não pela perturbação ε. Em ε=0.012 a L2 medida foi ~284 (vs ~20 esperado em normspace, ou ~4.7 em [0,1]) — |diff| médio por pixel era 0.69 em vez de 0.053. A Fase 2 pré-fix reportou "AUC flat em ε" — artefato: a detectabilidade vinha majoritariamente do sinal OOD do clip, que é ε-independente, não da adversarialidade.

Após o fix:
- L2 por imagem em ε=0.012 cai de ~284 → ~20.5 (norm space) / ~4.7 ([0,1] space).
- |diff| médio por pixel = 0.053 (= 0.012/avg_std) — como previsto teoricamente.
- Curva AUC-vs-ε sai de "flat ~0.88" para "crescente 0.65→0.80+" — H1 falha honestamente, o que é o resultado cientificamente correto.

### Trade-offs aceitos
- Qualquer comparação com números pré-fix (Fase 0 baseline 0.898, Fase 1 clean_only 0.881, Fase 2 pré-fix sweep) é **inválida** para inferência sobre H1/H2. Documentado nos resultados da Fase 2.
- Stego-text (`stego_text.py`) e perturbações benignas (`benign_perturbations.py`) já usam `_unnormalize` em `generate_attacks.py` antes de aplicar, então estão corretas — não precisam do mesmo fix.
- A convenção agora é: **pipeline data flow em normalized space; attacks desnormalizam internamente**. Mudar para um pipeline "pure [0,1]" ficaria mais limpo mas exige refator maior.

### Gatilhos de revisão
- Adicionar um teste unitário em `tests/` medindo L2 de FGSM e PGD por imagem — garantir L2 < 1.5×(ε×sqrt(N_pixels)/avg_std) para pegar regressões.
- Se um dia mudarmos para usar um dataloader sem Normalize (ou que retorna imagens em [0,1]), revisitar: nesse caso as rotinas não precisam do unnormalize/renormalize.

---

## D9 — Batch size 32 + num_workers 4 no pipeline base

**Data**: 2026-04-23
**Status**: adotada (corrigida durante Fase 0 T0.4)

### Decisão
`config/base.yaml` usa `batch_size: 32` e `num_workers: 4` no bloco `dataset`. Valida para todos os CLIs downstream que consomem o mesmo config.

### Alternativas consideradas
- batch 128 (original do base.yaml): OOM em `generate_attacks` com FGSM pois backward sobre o input dobra memória vs forward-only. Na GTX 1060 de 6GB, bate OOM tentando alocar ~222 MB adicionais.
- batch 64: cabe, mas ~50% mais lento por step em wall-time no probe (backbone frozen).
- num_workers 0 (original): dataloader bloqueia a GPU durante I/O + upscale 32→224 (transform PIL CPU-bound).

### Motivação
- GTX 1060 6GB + ViT-B/16 224px + FGSM backward = cap efetivo em batch ≤ ~48.
- CIFAR-10 32×32 → 224×224 via PIL é CPU-bound; 4 workers saturam o pipeline.
- batch 32 é conservador, deixa ~3 GB livres — margem pra Fases futuras que podem adicionar algo (adaptive attacks, bigger SAE, etc.).

### Trade-offs aceitos
- Sweeps mais lentos (~5 min por pipeline × 8 ε = 40 min total; com batch 128 seria ~3×).
- Detector treina em N=50×32=1600 samples/variante em vez de 50×128=6400. AUC absoluto sofre; o shape da curva AUC-vs-ε é o que importa para H1/H2.

### Gatilhos de revisão
- Se migrarmos para GPU maior (24 GB+): voltar a batch 128 ou 256, MAX_BATCHES cai proporcional.
- Se num_workers>4 virar gargalo de RAM: voltar para 2.

---

## D10 — SAE sparsity_coeff = 0.1 como default

**Data**: 2026-04-23
**Status**: adotada (Fase 1 empírica)

### Decisão
`config/sae/default.yaml` usa `sparsity_coeff: 0.1`. Override por CLI via `--sparsity-coeff`.

### Alternativas consideradas
- 0.001 (original): produz L0 ~364/1024 = 35% ativos — SAE essencialmente denso. Falha o gate T1.3 (L0 < 20%) definido no PLAN.md.
- 0.01: L0 ~309, ainda muito denso.
- 0.05: L0 ~205, no limite do gate.
- **0.1**: L0 ~130 (~13%), FVE 0.94, dead 3-4% — passa todos os gates de T1.3.
- 0.3+: não testado no sweep, mas provável que colapse FVE.

### Motivação
Com `latent_dim=1024` e `input_dim=768` (overcomplete 33%), e L1 penalty como única pressão de esparsidade, coeficientes pequenos (1e-3) dão um SAE essencialmente identidade. A "sparsity" reportada durante treino era ~1e-4, peso efetivo na loss ~1e-7 — dominado pelo recon. O fit empírico mostrou que coef > 0.05 é necessário para L0 cair abaixo do gate.

### Trade-offs aceitos
- FVE cai levemente (0.944 → 0.939). Aceitável.
- Coef 0.1 é forte o bastante pra fazer o SAE "pagar" pelos ativos, mas não tão forte que colapse para ~10 ativos. Sweet spot empírico.
- L0 = 130 ainda não é "monossêmico" no sentido de Bricken 2023 (onde L0 << 50 em escalas maiores). Para ablação séria precisa de TopK ou JumpReLU (fora do escopo da Fase 1).

### Gatilhos de revisão
- Se T1.3 falhar em dados novos (outro dataset, outro modelo): re-sweepar.
- Se o detector não treinar bem sobre latents com L0 ~130: talvez precise de L0 menor (coef maior, aceitando perda de FVE).

---

## D11 — MAX_BATCHES=50 como default de pipeline-run

**Data**: 2026-04-23
**Status**: adotada

### Decisão
`scripts/run_pipeline.sh` e `scripts/magnitude_sweep.sh` usam `MAX_BATCHES=50` por default via env var. Combinado com `batch_size=32`, isto dá **1600 amostras por variante** (clean/fgsm/stego), **4800 amostras totais** por detector.

### Alternativas consideradas
- MAX_BATCHES=2 (default do CLI `generate_attacks`): smoke-test rápido (~5s por stage), mas detector recebe 64 amostras/variante e produz AUC de ruído (vi AUC=0.22 / 0.32 em smokes pré-fix).
- MAX_BATCHES=N (CIFAR-10 completo): N_max = 50000/32 ≈ 1562 batches. Um sweep de 8 ε's com esse N levaria ~20 horas.
- MAX_BATCHES=200 (~6400/variante): melhor AUC absoluta, mas 4× o tempo. Mitigado: se o shape da curva AUC-vs-ε se mantém em 50 e 200, 50 é suficiente pra H1/H2.

### Motivação
- 1600/variante já dá detector logístico treinável em 1024-d latents sem overfitting extremo.
- Sweep de 8 ε's termina em ~40 min, cabe numa sessão interativa.
- Override explícito via env (`MAX_BATCHES=200 bash ...`) pra quando precisar mais poder estatístico.
- Default do CLI `generate_attacks --max-batches` continua 2 (debug-friendly sozinho); só os scripts elevam para 50.

### Trade-offs aceitos
- AUC absoluto mais baixo (ex: 0.80 em Fase 1 v2 pode ser 0.85+ com MAX_BATCHES=200). O **shape da curva** (H1) e o **gap entre adv vs benigno** (H2) são os que importam — ambos são comparações relativas dentro do mesmo MAX_BATCHES.
- Um seed só. Para replicar estatisticamente, repetir sweep com SEED=1, SEED=2, etc. Fica para o gate de publicação.

### Gatilhos de revisão
- Se resultados finais passarem todos os gates: rodar uma replicação com MAX_BATCHES=200 + 3 seeds antes de qualquer divulgação externa.
- Se Fase 3 (H2) der gap ambíguo (e.g. 0.2-0.3): aumentar MAX_BATCHES para reduzir variância, antes de declarar H2 falha.

---

## D12 — Gates da Fase 5 (G5.3, A5.4) — valores congelados

**Data**: 2026-07-02
**Status**: congelada (gates fixos no [PLAN.md](PLAN.md) Fase 5)

### Decisão
Congelamento dos thresholds da Fase 5 (robustez do gap não-saturado + ataque
adaptativo), nos valores abaixo. Segue a mesma disciplina de D6: declarados antes
dos runs que os julgam; não relaxar pós-facto.

- **G5.3** (existe componente adversarial-específica real?): `gap_z − 2·CI > 0.05`
  em ε ∈ {0.002, 0.004}, ≥2 camadas (mlp_0/6/10), ≥5 seeds. Anti-condição: se o gap
  em **logit(AUC)** em `x` for compatível (dentro do CI) com o de `z`, proíbe-se a
  leitura "SAE amplia especificidade".
- **A5.4-a** (evasão bem-sucedida, conjuntivo): ASR ≥ 0.5 ∧ deslocamento de ativação
  ≤ p95 da variação clean-vs-clean ∧ AUC do melhor sinal do zoo ≤ 0.6.
- **A5.4-b** (evasão impossível): ASR < 0.2 antes de o deslocamento entrar na banda
  clean. Zona [0.2, 0.5) = reportar a curva ASR × deslocamento × AUC (sem gate).
- Teto de ε do atacante = 0.032; deslocamento medido na(s) camada(s) do G5.3.

### Motivação
Racional de cada valor:
- **0.05 (G5.3)** é barra de *existência* (gap > 0), distinta do gate H2 de 0.3 que
  testava *dominância* e segue falho. Calibrada ao ruído entre-seeds do multiseed
  D3.b (std ~0.017 → std do gap ~0.02); exige gap observado ~0.09+ para passar.
- **ε=0.002** remove compressão de teto (FGSM ~0.785, longe de 1.0), onde 0.004
  ainda está em 0.93.
- **≥2 camadas / ≥5 seeds** separam propriedade-do-sinal de idiossincrasia (só mlp_11
  passou health no D3.b) e fixam o CI (padrão do multiseed).
- **Anti-condição em logit** impede escolher pós-facto a escala que favorece a
  narrativa: gap_z(0.199) > gap_x(0.066) bruto pode ser só compressão de teto (`x`
  em 0.989).
- **A5.4:** ASR≥0.5 mantém o ataque como ataque (stego ASR≈0 já mostrou que
  perturbação inofensiva é indetectável); p95 define "dentro do ruído limpo" pelo
  chão natural, tornando o resultado independente do nosso probe; AUC≤0.6 =
  indetectável com margem (0.5 exato inatingível com SE~0.02). ASR<0.2 para o
  fracasso porque ~4% já erra em clean ⇒ ASR nunca é 0.

### Trade-offs aceitos
- Qualquer ponto na faixa razoável é defensável; a escolha é *arbitrária mas
  principiada*. O que dá validade ao pré-registro é fixar antes dos runs julgadores,
  não a unicidade do valor. O gap v2 já observado (ε=0.004) não é um run julgador de
  G5.3, logo não contamina o congelamento.
- Se o resultado cair na zona cinzenta de A5.4 [0.2, 0.5), a conclusão é a *curva*,
  não um veredito binário — postura correta, contraintuitiva para quem quer um
  "sim/não".

### Gatilhos de revisão
- Nenhum relaxamento pós-facto (guardrail 3). Ajuste só é legítimo **antes** do
  respectivo run, com justificativa técnica registrada aqui.
- Execução da 5.4 aguarda o zoo (5.2, define o "melhor sinal" a atacar) e a decisão
  de escopo (workshop vs tese), registrada no [CLUSTER_NOTES.md](CLUSTER_NOTES.md).

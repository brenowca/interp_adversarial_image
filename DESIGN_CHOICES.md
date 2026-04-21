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

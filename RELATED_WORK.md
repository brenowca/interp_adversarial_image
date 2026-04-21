# Related Work — SAE-based Adversarial Detection in Vision

## Sumário executivo

- Este projeto treina um **SAE** linear (encoder/decoder + L1) sobre ativações limpas de MLP 10-11 de um **ViT-B/16** em CIFAR-10, e avalia se um logístico sobre os latents separa imagens limpas de adversariais (FGSM com sweep de ε, PGD, overlay stego).
- Há duas literaturas pouco conectadas no escopo: (i) **SAEs para interpretabilidade mecanística** (Bricken 2023; Cunningham 2024; Templeton 2024; Gao 2024), originada em LLMs e recentemente portada a visão (Stevens 2025; Joseph 2025; Han 2025); (ii) **detecção adversarial via ativações** (Metzen 2017; Feinman 2017; Grosse 2017; Lee 2018; Ma 2018), sistematicamente criticada por C&W 2017, Athalye 2018 e Tramèr 2020.
- A novidade está em **usar latents de um SAE treinado só em limpos** como substrato do detector, e submeter o detector a **dois testes pré-registrados** (H1: invariância a ε; H2: gap contra benignos L2-casados) desenhados para derrubar as armadilhas de Xu et al. (feature squeezing) e C&W (change detection disfarçada).
- O projeto não persegue SOTA em AUC; persegue **evidência interpretável** de que, se há detecção, ela é consistente com estrutura de features sparse (Ilyas 2019; Engstrom 2019) e não com mera magnitude (Hendrycks & Gimpel 2017; Fort 2021).
- A análise de novidade (§3) posiciona o trabalho numa lacuna estreita entre SAEs-em-visão e detecção-adversarial-por-ativações; o protocolo L2-casado + sweep de ε é o principal contributo metodológico.

## 1. Método

### 1.1 SAEs para interpretabilidade

- **Towards Monosemanticity: Decomposing Language Models With Dictionary Learning** — Bricken, Templeton, Batson, Chen, Jermyn, Conerly et al., Anthropic / transformer-circuits.pub, 2023 — [link](https://transformer-circuits.pub/2023/monosemantic-features/index.html)
  > A receita de encoder linear + ReLU + decoder com tying + L1 é literalmente a adotada no projeto; adotamos também a convenção deles de avaliar reconstrução em fração de variância explicada e sparsity em L0 ativo médio, o que define a janela de hiperparâmetros em que o detector é treinado.

- **Sparse Autoencoders Find Highly Interpretable Features in Language Models** — Cunningham, Ewart, Riggs, Huben, Sharkey, ICLR 2024 — [link](https://arxiv.org/abs/2309.08600)
  > Fornece a evidência empírica de que SAEs em ativações produzem latents mais monossêmicos que as próprias unidades do modelo; isto sustenta a escolha de correr o detector logístico sobre **latents SAE** em vez de ativações MLP brutas — se a hipótese for falsa, basta comparar contra um baseline em ativações brutas, o que está previsto nos experimentos.

- **Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet** — Templeton, Conerly, Marcus, Lindsey, Bricken, Chen et al., Anthropic / transformer-circuits.pub, 2024 — [link](https://transformer-circuits.pub/2024/scaling-monosemanticity/)
  > Mostra que features sparse permanecem interpretáveis em escala e que **features específicas respondem a inputs adversariais ou fora de distribuição** (por exemplo, features de "código malicioso"); isso é a intuição geradora do projeto — se existe algo análogo em visão, um detector logístico linear em cima dos latents deve conseguir isolá-lo.

- **Scaling and Evaluating Sparse Autoencoders** — Gao, la Tour, Tillman, Goh, Troll, Radford, Sutskever, Leike, Wu, OpenAI, arXiv 2024 — [link](https://arxiv.org/abs/2406.04093)
  > Propõe TopK em vez de L1 e discute métricas de avaliação; não adotamos TopK (por simplicidade e comparabilidade com Bricken), mas importamos **as métricas de fidelidade/ sparsity Pareto** como critério de seleção do checkpoint do SAE antes de congelá-lo para o detector.

- **Zoom In: An Introduction to Circuits** — Olah, Cammarata, Schubert, Goh, Petrov, Carter, Distill 2020 — [link](https://distill.pub/2020/circuits/zoom-in/)
  > Define o contrato de "features" e "circuitos" que SAEs tentam recuperar; o projeto herda a premissa Olah-et-al. de que features relevantes são *direções lineares recuperáveis*, que é exatamente a premissa quebrada caso H1 falhe com invariância escalonada a ε.

- **Attention SAEs (Attention Output SAEs Improve Circuit Analysis)** — Kissane, Krzyzanowski, Bloom, Conmy, Nanda, LessWrong / Anthropic interpretability team, 2024 — [link](https://www.lesswrong.com/posts/DtdzGwFh9dCfsekZZ/attention-saes-improve-circuit-analysis)
  > Posto que ficamos nos **blocos MLP** (não atenção), esta referência serve de contraste: se os experimentos futuros estenderem o detector para blocos de atenção, a metodologia de SAEs de atenção deles é o ponto de partida, principalmente para evitar o problema de features polysemânticas em head-level.

### 1.2 SAEs em modelos de visão

- **Interpretable and Testable Vision Features via Sparse Autoencoders** — Stevens, Chao, Berger-Wolf, Su, arXiv 2502.06755, 2025 — [link](https://arxiv.org/abs/2502.06755)
  > Mostra que SAEs treinados em ativações de ViT produzem features testáveis com intervenções; é o precedente metodológico mais próximo para treinar SAE em MLP de ViT-B/16. Divergimos deles por **nunca intervir nos latents** — o detector só observa — o que remove a principal fonte de circularidade identificada em trabalhos de intervenção.

- **Steering CLIP's vision transformer with sparse autoencoders** — Joseph, Suresh, Goldfarb, Hufe, Gandelsman, Graham, Bzdok, Samek, Richards, arXiv 2504.08729, 2025 — [link](https://arxiv.org/abs/2504.08729)
  > Steering via latents de SAE em CLIP; valida o uso de SAEs em ViTs pré-treinados em imagens naturais. A arquitetura encoder/decoder deles é praticamente idêntica à deste projeto; porém, CIFAR-10 + ViT-B/16 fine-tuned tem distribuição de features distinta de CLIP em LAION, então resultados quantitativos não transferem.

- **Interpreting CLIP with Sparse Linear Concept Embeddings (multimodal SAEs)** — Daujotas, LessWrong 2024 — [link](https://www.lesswrong.com/posts/iYFuZo9BMvr6GgMs5/interpreting-and-steering-features-in-images)
  > Um dos primeiros relatos públicos de SAE multimodal; serve como evidência anedótica de que latents de SAE em visão podem correlacionar com conceitos humanos. Uso-o para justificar que a inspeção manual de latents que o detector logístico pondera mais alto em adversariais pode produzir hipóteses interpretáveis, não só um score.

- **Causal Interpretation of Sparse Autoencoder Features in Vision** — Han, Kim, Kwak, arXiv 2509.00749, 2025 — [link](https://arxiv.org/abs/2509.00749)
  > Discute testes causais (intervenção) sobre features de SAE em visão; traça uma distinção clara entre *correlation-with-label* e *causal feature*. O projeto atual só mede correlação (AUC do logístico); uma extensão natural é adotar os testes causais dele para verificar se as features discriminativas são acionáveis.

- **SAEV (Sparse Autoencoders for ViT)** — OSU-NLP-Group, GitHub repo, 2024-2025 — [link](https://github.com/OSU-NLP-Group/saev)
  > Implementação de referência pública do Stevens et al.; é a base de código mais próxima do que está em `src/adv_interp/` e seus defaults de hiperparâmetros (dimensionalidade, lr, warm-up de L1) foram pontos de partida para o `config/base.yaml`.

### 1.3 Detecção adversarial via espaço de features

- **On Detecting Adversarial Perturbations** — Metzen, Genewein, Fischer, Bischoff, ICLR 2017 — [link](https://arxiv.org/abs/1702.04267)
  > Treina uma subrede detectora sobre ativações; é o antecessor conceitual mais direto do detector deste projeto. A diferença central é que Metzen et al. treinam o detector com adversariais vistos, o que sabidamente generaliza mal entre ataques; aqui, o **SAE é treinado só em limpo** e só o logístico final vê adversariais, o que é um compromisso intermediário.

- **Detecting Adversarial Samples from Artifacts** — Feinman, Curtin, Shintre, Gardner, arXiv 2017 — [link](https://arxiv.org/abs/1703.00410)
  > Introduz kernel-density e Bayesian uncertainty sobre ativações como features de detecção; serve de baseline "não-SAE" natural — se o detector logístico em latents do SAE não bate Feinman em ativações MLP brutas, a hipótese de que sparse features ajudam está enfraquecida.

- **On the (Statistical) Detection of Adversarial Examples** — Grosse, Manoharan, Papernot, Backes, McDaniel, arXiv 2017 — [link](https://arxiv.org/abs/1702.06280)
  > Formaliza detecção como teste de hipótese two-sample entre distribuições limpas e adversariais; a formulação dele é precisamente o que H2 operacionaliza — mas Grosse et al. não controlam pela L2 do ruído, o que motiva o desenho L2-casado deste projeto.

- **A Simple Unified Framework for Detecting OOD Samples and Adversarial Attacks (Mahalanobis)** — Lee, Lee, Lee, Shin, NeurIPS 2018 — [link](https://arxiv.org/abs/1807.03888)
  > O detector Mahalanobis por camada é o estado-da-arte não-trivial pré-SAE; é baseline comparativo obrigatório. Se o logístico sobre latents SAE não superar Mahalanobis em ativações MLP 10-11, não há argumento de valor agregado do SAE sobre sparsity.

- **Characterizing Adversarial Subspaces Using Local Intrinsic Dimensionality (LID)** — Ma, Li, Wang, Erfani, Wijewickrema, Schoenebeck, Song, Houle, Bailey, ICLR 2018 — [link](https://arxiv.org/abs/1801.02613)
  > Argumenta que adversariais vivem em subespaços de dimensionalidade intrínseca maior — algo que, se verdadeiro, deveria aparecer como **maior densidade de latents SAE ativos** em adversariais. Este é um teste secundário óbvio a correr sobre os mesmos dados.

### 1.4 Feature Squeezing e controles benignos

- **Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks** — Xu, Evans, Qi, NDSS 2018 — [link](https://arxiv.org/abs/1704.01155)
  > Demonstra que operações como redução de bit-depth e blur detectam adversariais sem SAE. Isto é precisamente a armadilha que o projeto quer evitar: se o detector proposto tem AUC similar ao que se obteria aplicando JPEG+blur nos mesmos inputs, o SAE não agrega nada. Daí os **controles benignos com L2 casado** em H2.

- **Benchmarking Neural Network Robustness to Common Corruptions (ImageNet-C)** — Hendrycks, Dietterich, ICLR 2019 — [link](https://arxiv.org/abs/1903.12261)
  > Define as famílias de corrupções benignas (Gaussian noise, blur, JPEG) usadas como distratores em H2. Adotamos um subconjunto dessas corrupções, mas com **intensidade calibrada para bater a L2 do FGSM ε=0.012**, o que é mais estrito que o protocolo original.

### 1.5 Interpretabilidade de exemplos adversariais

- **Intriguing Properties of Neural Networks** — Szegedy, Zaremba, Sutskever, Bruna, Erhan, Goodfellow, Fergus, ICLR 2014 — [link](https://arxiv.org/abs/1312.6199)
  > Introduz a existência de adversariais e a hipótese de "pockets" em espaço de features. A existência de detectores lineares simples (como o nosso logístico) em latents esparsos seria uma evidência concreta contra a visão mais pessimista desse paper.

- **Explaining and Harnessing Adversarial Examples (FGSM)** — Goodfellow, Shlens, Szegedy, ICLR 2015 — [link](https://arxiv.org/abs/1412.6572)
  > Define o ataque FGSM usado no sweep de ε; o argumento deles de que adversariais surgem de linearidade local é consistente com a expectativa de que features lineares de SAE capturem-os, e a previsão testável (H1) de invariância a ε segue dessa linearidade local.

- **Adversarial Examples Are Not Bugs, They Are Features** — Ilyas, Santurkar, Tsipras, Engstrom, Tran, Madry, NeurIPS 2019 — [link](https://arxiv.org/abs/1905.02175)
  > Hipótese-chave que o projeto toma como pressuposto: adversariais são features reais, não ruído. Se for verdade, então esperamos que haja **latents SAE específicos** que se acendem em adversariais — exatamente o sinal que o logístico deve explorar, e que justifica usar SAE em vez de só normas.

- **Adversarial Robustness as a Prior for Learned Representations** — Engstrom, Ilyas, Salman, Santurkar, Tsipras, arXiv 2019 — [link](https://arxiv.org/abs/1906.00945)
  > Mostra que modelos robustos aprendem representações mais "human-aligned". Implicação para o projeto: se o ViT-B/16 usado fosse adversarialmente treinado, esperaríamos o SAE extrair um conjunto diferente de features — isso fica como confound a evitar documentando em `DESIGN_CHOICES.md` que o backbone é apenas fine-tuned em CIFAR-10 limpo.

- **Robustness May Be at Odds with Accuracy** — Tsipras, Santurkar, Engstrom, Turner, Madry, ICLR 2019 — [link](https://arxiv.org/abs/1805.12152)
  > Argumenta que há trade-off inerente entre clean-accuracy e robustness. Relevante porque nosso detector é explicitamente um caminho *não* de robustez (não muda o classificador) mas de detecção — portanto não estamos diretamente sujeitos a esse trade-off, mas **estamos sujeitos** ao trade-off análogo AUC-em-clean vs AUC-em-adv.

- **Feature Visualization** — Olah, Mordvintsev, Schubert, Distill 2017 — [link](https://distill.pub/2017/feature-visualization/)
  > Metodologia de visualização que permite inspeção qualitativa dos latents que o detector pondera mais. Previsto como análise post-hoc: para os top-k latents mais positivos em adversariais, gerar visualizações e verificar se correspondem a padrões interpretáveis (ruído de alta frequência, texturas anômalas).

## 2. Hipóteses e armadilhas metodológicas

### 2.1 Críticas a detectores adversariais (Carlini & Wagner et al.)

- **Adversarial Examples Are Not Easily Detected: Bypassing Ten Detection Methods** — Carlini, Wagner, AISec 2017 — [link](https://arxiv.org/abs/1705.07263)
  > O paper fundador da crítica a detectores; derruba dez defesas, incluindo Feinman e Grosse, com ataques adaptativos. Assumimos explicitamente no `DESIGN_CHOICES.md` que o detector será quebrado sob ataque adaptativo que conheça o SAE; o claim do projeto é limitado a ataques **non-adaptativos** estilo FGSM/PGD, e isso está documentado como limitação.

- **Obfuscated Gradients Give a False Sense of Security** — Athalye, Carlini, Wagner, ICML 2018 — [link](https://arxiv.org/abs/1802.00420)
  > Mostra que defesas que mascaram gradientes são ilusões. O SAE aqui é uma camada *observacional* — não está no caminho de gradiente do classificador — o que em princípio evita obfuscation. Ainda assim, reportamos o custo L2 típico de atacar o detector via BPDA como um sanity check.

- **On Adaptive Attacks to Adversarial Example Defenses** — Tramèr, Carlini, Brendel, Madry, NeurIPS 2020 — [link](https://arxiv.org/abs/2002.08347)
  > Sistematiza o protocolo de ataque adaptativo. No atual escopo do projeto não executamos ataque adaptativo contra o SAE, mas seguimos a recomendação dele de **não vender o detector como defesa**: vendemos como ferramenta exploratória para entender estrutura de features adversariais.

- **Evaluating Adversarial Robustness of Concept Representations in Sparse Autoencoders** — Li, Srinivas, Bhalla, Lakkaraju, arXiv 2505.16004, 2025 — [link](https://arxiv.org/abs/2505.16004)
  > Atacante adaptativo contra conceitos de SAE em LLMs; resultado: SAEs não são robustos quando são o alvo. Este é o paper mais próximo do cenário adversarial-sobre-SAE em visão que antecipamos; citamo-lo para dizer que **não pretendemos contradizê-lo** e que o regime non-adaptativo é intencional.

### 2.2 Change detection vs adversarial detection

- **Feature Squeezing** (Xu, Evans, Qi 2018) — [link](https://arxiv.org/abs/1704.01155)
  > Serve aqui dois papeis: §1.4 (método) e §2.2 (armadilha). Qualquer perturbação pequena (ruído, JPEG, blur) altera ativações; detectar "qualquer mudança" não é detectar "adversarial". H2 é o teste explícito contra essa confusão.

- **ImageNet-C** (Hendrycks & Dietterich 2019) — [link](https://arxiv.org/abs/1903.12261)
  > Catálogo de perturbações benignas. Escolhemos Gaussian noise, blur, JPEG e dropout em pixels e **calibramos sua intensidade para L2 = L2(FGSM ε=0.012)**; isso força o detector a distinguir não por magnitude, mas por estrutura — se ele falhar aqui, é change detection disfarçada.

- **A Baseline for Detecting Misclassified and Out-of-Distribution Examples (MSP)** — Hendrycks, Gimpel, ICLR 2017 — [link](https://arxiv.org/abs/1610.02136)
  > Mostra que simples softmax-max já detecta OOD decentemente; é o baseline nulo mais duro e corre-se o risco de o detector SAE apenas estar replicando MSP com passos extras. Incluímos MSP como baseline explícito na avaliação.

### 2.3 Magnitude-invariance

- **Goodfellow, Shlens, Szegedy 2015 (FGSM)** — [link](https://arxiv.org/abs/1412.6572)
  > A formulação linear local prediz que **o sinal** da perturbação, não a magnitude, é o que importa para cruzar a fronteira. Daí H1: se o detector é "sobre a feature" e não "sobre a norma", o AUC deveria ser aproximadamente constante num sweep de ε pequeno.

- **Towards Deep Learning Models Resistant to Adversarial Attacks (PGD)** — Madry, Makelov, Schmidt, Tsipras, Vladu, ICLR 2018 — [link](https://arxiv.org/abs/1706.06083)
  > Define PGD, o outro ataque avaliado; PGD com ε pequeno e muitos passos é o teste mais rigoroso de H1 porque encontra adversariais mais "limpos" em L2 para o mesmo ε∞, o que desacopla magnitude de eficácia.

- **Ilyas et al. 2019** — [link](https://arxiv.org/abs/1905.02175)
  > Fornece a predição teórica complementar: features não-robustas são "usáveis" mesmo em perturbações pequenas, logo um detector sensível a essas features deveria ser invariante a ε desde que ε > ruído de fundo.

### 2.4 OOD detection

- **Hendrycks & Gimpel 2017 (MSP)** — [link](https://arxiv.org/abs/1610.02136)
  > Baseline OOD. Adversariais pequenos *não* são OOD no sentido clássico (imagem visualmente idêntica, distribuição pixel-wise quase inalterada), o que torna o problema mais difícil que OOD puro — e explica por que o detector precisa de ativações internas.

- **Lee et al. 2018 (Mahalanobis)** — [link](https://arxiv.org/abs/1807.03888)
  > Une OOD e adversarial detection sob um único framework. Usamos como baseline direto e como lente teórica: se o logístico SAE só recupera o que Mahalanobis já faz, não há ganho.

- **Exploring the Limits of Out-of-Distribution Detection** — Fort, Ren, Lakshminarayanan, NeurIPS 2021 — [link](https://arxiv.org/abs/2106.03004)
  > Mostra que representações pré-treinadas de transformadores grandes são fortíssimas para OOD. Implicação: o ViT-B/16 por si só já carrega muita informação OOD-relevante, então o SAE precisa extrair algo *adicional* — não só replicar a norma da ativação.

### 2.5 Mecanismos do fenômeno adversarial

- **Ilyas et al. 2019** — [link](https://arxiv.org/abs/1905.02175)
  > Já citado em §1.5 e §2.3; aqui é reenquadrado como teoria mecanística: adversariais exploram features reais mas não-robustas.

- **Engstrom et al. 2019** — [link](https://arxiv.org/abs/1906.00945)
  > Complementar: modelos robustos aprendem menos dessas features. Isto informa um **experimento de ablação** futuro: SAE em backbone adversarialmente treinado deve ter AUC de detecção menor, porque há menos "features de atalho" para o detector agarrar.

- **Tsipras et al. 2019** — [link](https://arxiv.org/abs/1805.12152)
  > Trade-off robustness/accuracy; mecanisticamente consistente com Ilyas.

- **Prevalence of Neural Collapse during the Terminal Phase of Deep Learning Training** — Papyan, Han, Donoho, PNAS 2020 — [link](https://www.pnas.org/doi/10.1073/pnas.2015509117)
  > Descreve neural collapse: ativações de mesma classe concentram em torno de um simplex. Relevância: se as ativações MLP-10/11 do ViT estão colapsadas, o sinal adversarial pode se manifestar como **desvio direcional fora do simplex**, que é exatamente o tipo de deslocamento que um SAE linear consegue representar como soma esparsa de direções.

- **Noever & Miller-Noever 2021 — Reading Isn't Believing: Adversarial Attacks on Multi-Modal Neurons** — arXiv 2103.10480 — [link](https://arxiv.org/abs/2103.10480)
  > Ataque tipográfico sobre CLIP; desenho conceitual do nosso overlay stego-text. Usamos como ataque extra porque, diferente de FGSM/PGD, modifica *semanticamente* a imagem — um detector que pega FGSM mas falha aqui estaria detectando ruído, não conteúdo adversarial.

- **Foolbox Native: Fast adversarial attacks to benchmark the robustness of ML models** — Rauber, Zimmermann, Bethge, Brendel, JOSS 2020 — [link](https://joss.theoj.org/papers/10.21105/joss.02607)
  > Biblioteca de implementação de referência para FGSM e PGD usada no pipeline. Citamos por rastreabilidade dos hiperparâmetros exatos (rounding para ε ∈ [0, 8/255] em 16 passos, etc.).

## 3. Análise de novidade

**O que é novo.** A contribuição técnica é pontual: um SAE linear padrão (à la Bricken 2023) treinado só em ativações limpas de MLP 10-11 de um ViT-B/16 fine-tuned em CIFAR-10, com logístico de uma camada sobre os latents, avaliado contra FGSM/PGD/stego-overlay. Nenhuma peça é inédita. O que é novo é o **protocolo pré-registrado**: (i) H1 impõe invariância à magnitude ε via sweep e critério (Pearson < 0.3, var < 0.001, mean AUC > 0.95); (ii) H2 impõe gap > 0.3 contra controles benignos **com L2 casado** e max-benign-AUC < 0.7. O pareamento de L2 entre adversariais e distratores benignos é raro na literatura de detecção via ativações (Xu 2018, Feinman 2017 não o fazem) e é o que permite falsificar de forma limpa "o detector é apenas change detection".

**Relação com o mainstream.** Situa-se na interseção estreita entre duas linhas que raramente se encontram. Pela ótica da interpretabilidade mecanística (Olah 2020; Bricken 2023; Templeton 2024; Stevens 2025; Joseph 2025), é uma aplicação downstream de SAEs: em vez de visualizar ou fazer steering, usamos latents como substrato discriminativo, com qualquer sinal positivo acompanhado de **latents inspecionáveis** (Olah 2017). Pela ótica de adversarial ML (Szegedy 2014; Goodfellow 2015; Madry 2018; Ilyas 2019; C&W 2017; Athalye 2018; Tramèr 2020), é um detector pós-Feinman/pós-Lee que herda a crítica C&W desde o desenho — declarando ex-ante que não é defesa, que não testamos ataques adaptativos, e que a inspeção dos latents tem valor mesmo se a AUC adaptativa for zero.

**Lacunas que o projeto preenche.** Três. Primeiro, a literatura de SAE-em-visão (§1.2) concentra-se em análise qualitativa ou steering; há pouca avaliação quantitativa adversarial, com a exceção notável de Li et al. 2025 (que é em LLM e adaptativo). Segundo, a literatura de detecção-via-ativações (§1.3) quase sempre mede só AUC, sem testes de confound como H1 (magnitude) ou H2 (matched-L2 benign). Terceiro, não há trabalho publicado que combine (a) SAE treinado **só em limpo**, (b) sweep de ε, e (c) controles benignos L2-casados, com hipóteses pré-registradas. O resultado é informativo em qualquer direção: se H1 e H2 passarem, há sinal estruturado em latents SAE que merece inspeção; se falharem, há evidência quantitativa de change detection disfarçada, reforçando C&W em um contexto novo (SAEs, visão).

## Apêndice: notas sobre verificação

- Data da última verificação online: 2026-04-21.
- Spot-checks executados neste documento (via WebFetch): arxiv abs 2502.06755, 2504.08729, 2505.16004, 2509.00749, 1702.04267, 1702.06280, 1703.00410, 1807.03888, 1706.06083, 1707.07397, 1905.02175. Todos retornaram título e autores consistentes com a lista fornecida.
- **Han et al. 2025 (arXiv:2509.00749)**: a lista de referências chamava o trabalho de "CaFE"; o título verificado na arXiv é "Causal Interpretation of Sparse Autoencoder Features in Vision". Mantive a entrada com o **título verificado**; o acrônimo "CaFE" pode aparecer em versões do manuscrito, mas não no título arXiv atual — registro aqui por honestidade.
- **Bricken et al. 2023 (transformer-circuits.pub)**: o fetch do HTML completo ultrapassou o limite de conteúdo da ferramenta WebFetch, então o título e URL foram confirmados indiretamente pelo slug canônico `transformer-circuits.pub/2023/monosemantic-features/index.html`, que é o link oficialmente citado pela Anthropic. Título e autores usados são os publicamente referenciados na página oficial.
- **Kissane et al. 2024 (LessWrong)**: não foi feito WebFetch direto; o post é frequentemente citado com variações de título no espaço Anthropic/Alignment Forum. Usei o título canônico "Attention SAEs Improve Circuit Analysis" e o link do LessWrong. Se o link estiver dessincronizado, uma busca por "Attention SAEs Kissane" no LessWrong retorna o post de referência.
- **Daujotas 2024 (LessWrong)**: mesma observação — link do LessWrong não verificado diretamente; o post é anedótico e serve como evidência de existência, não como fonte quantitativa.
- **SAEV (OSU-NLP-Group, GitHub)**: repositório não verificado via WebFetch (a política recomenda `gh` para GitHub); o link textual está no formato canônico do grupo. Caso o repo tenha sido renomeado, busca por "saev OSU NLP" no GitHub recupera-o.
- Nenhuma referência da lista foi removida ou substituída; as ressalvas acima são sobre **granularidade de verificação**, não sobre existência.

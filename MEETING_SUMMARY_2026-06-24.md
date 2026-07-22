# Resumo para reunião — 2026-06-24 (1 página)

**TL;DR.** Achamos que o protocolo de detecção canônico estava defeituoso; corrigimos
e re-rodamos. Sob o protocolo correto, **H1 e H2 falham ainda mais nitidamente** —
mas a análise expôs algo mais profundo: **o SAE não está fazendo trabalho científico
para a detecção, e o sinal é detectável já na 1ª camada**, o que mina o framing de
"introspecção via SAEs". Precisamos decidir o escopo e a narrativa do paper.

---

### 1. O que mudou (metodologia)
O número canônico antigo (AUC ~0.65, gap H2 0.12) foi medido **in-sample, pooled
(fgsm+stego), sem padronização**, com detector sub-otimizado, e em parte no head de
abril (sobrescrito). A camada "mlp_11" era na verdade **mlp_10** (bug silencioso).
Reescrevemos para: **grouped-CV por imagem, per-família, padronizado, logística
convergida, gate H2 isolado, camada explícita**. (Números antigos reprodutíveis no
SHA anterior; ver `RESEARCH_LOG` 2026-06-24 e `CRITIQUE_2026-06-24.md`.)

### 2. Resultados corrigidos (head de maio, layer_10)
**H1 (curva ε):** AUC sobe **0.67 → 1.0** e **satura** em ε≥0.012. Gate falha (escala
com magnitude). **H2 (matched-L2):** fgsm **0.9999**; benignos **0.85–0.94**; gap
**0.06**; gate falha (benignos quase tão detectáveis quanto FGSM).
⚠️ matched-L2 ainda **não medido** neste run (corrigido no código; v2 emite).

### 3. O achado que força decisão
Na nossa própria decomposição, a **ativação crua `x` (sem SAE)** dá **AUC = 1.0 em
todas as 6 camadas, incluindo mlp_0**; os latents do SAE `z` ≈ 1.0 (às vezes
menores). Consequências (dois críticos independentes convergiram):
- **"via SAEs" não se sustenta na detecção** — o SAE é removível sem mudar nenhum número.
- **mlp_0 = 1.0 ⇒ sinal de baixo nível (pixel-space), não introspecção** — e isso era
  uma anti-condição **pré-registrada** no `PLAN.md`/`RELATED_WORK.md`.
- **Saturação** torna os gates pouco informativos; o regime discriminante (ε≤0.004)
  não foi usado no H2.
- **Pergunta-título** ("o modelo *sabe*?") nunca foi operacionalizada — medimos
  separabilidade de distribuições.

### 4. O que está sólido (não jogar fora)
Disciplina de pré-registro respeitada; o **bug do clip** foi auto-detectado e o número
pior reportado; o protocolo grouped-CV mata leakage que infla a maioria dos papers. O
negativo **é publicável** — como paper de **métodos + resultado negativo** mais estreito.

### 5. Decisões para esta reunião
1. **Narrativa:** manter "Adversarial Introspection via SAEs" ou migrar para o reframe?
   → *"FGSM é linearmente separável de clean já na 1ª camada, igual a benignos
   L2-casados; sinal off-manifold de baixo nível; o SAE não adiciona sobre ativação
   crua; sonda linear+mean-pool não certifica ausência de sinal fino."*
2. **H2 em ε não-saturado (~0.004)?** Para o gap ter espaço de existir.
3. **Baselines obrigatórios:** rodar Mahalanobis/raw-`x` (barato, dados já existem) e
   **PGD** (marcado como "o teste mais rigoroso")?
4. **Converter "não vemos" → "não existe sinal legível":** sonda não-linear /
   não-mean-pooled?

*Itens 1–4 são decisão de vocês. O código do v2 (com L2 + guards) está pronto; o
re-run está pausado até definir o escopo.*

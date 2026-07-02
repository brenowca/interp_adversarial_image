# Memo de decisão — congelamento dos gates da Fase 5

**Para:** reunião com orientadores. **Tempo estimado:** ~10 min.
**O que se pede:** 6 decisões (D1–D6), cada uma com default proposto. Aceitar os
defaults é uma decisão válida. Nada da Fase 5.3/5.4 roda antes deste congelamento;
a 5.1 (PGD, Mahalanobis, sonda não-linear) já está pré-registrada e roda independente.

## Contexto mínimo (números do v2, ε=0.004, mlp_10, matched-L2 verificado)

| Fato | Valor | Fonte |
|---|---|---|
| gap FGSM−max(benigno) em latents `z` | **0.199** | `experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval/metrics.json` |
| gap em ativação crua `x` | **0.066** (0.989−0.923) | `experiments/2026-06-30_decomp-eps0004/outputs/decomposition_metrics.csv` |
| `‖r‖₂` escalar (magnitude pura) vs `r` vetorial | 0.594 vs 0.990 | idem |
| ASR: FGSM@0.004 / stego | 0.762 / ~0.001 | `metrics.json` (asr) |
| std multi-seed (D3.b, referência de ruído) | 0.017 | `D3b_RESULTS.md` |

Leitura em jogo: a maior parte do sinal é deslocamento off-manifold *direcional*;
resta um resíduo possivelmente adversarial-específico (o gap). A Fase 5 decide se
ele é real (G5.3) e se é evadível (A5.4). Os gates abaixo definem, ANTES de rodar,
o que conta como cada desfecho.

---

## D1 — Threshold do G5.3: existe componente específica? (default: 0.05)

Gate: `gap_z − 2·CI > θ` em ε∈{0.002, 0.004}, ≥2 camadas, ≥5 seeds.

- **θ baixo (0.05, default):** barra de *existência*. Conservador contra a NOSSA
  narrativa deflacionária — dificulta varrer o resíduo para debaixo do tapete.
  Com ruído ~0.02, exige gap observado ≳0.09.
- **θ alto (0.10+):** protege contra promover ruído a achado, mas cria incentivo
  errado (enterrar o resíduo que complica o título).
- Não confundir com o gate H2 (0.3): aquele testava "o detector é DIRIGIDO por
  especificidade" — falhou e permanece congelado/falho. θ testa "há ALGO acima de zero".

**Decisão:** θ = 0.05? ☐ sim ☐ outro: ____

## D2 — Anti-condição de escala (default: adotar como escrita)

`x`=0.989 está quase no teto, onde gaps são esmagados; `z`=0.932 não. A leitura
"o SAE amplia a especificidade" (gap_z 0.199 > gap_x 0.066) só é permitida se o
gap em **escala logit** de `z` exceder o de `x`. Se compatíveis em logit, a
diferença é artefato de compressão e a leitura fica proibida.

**Decisão:** adotar anti-condição em logit? ☐ sim ☐ não (justificar)

## D3 — Banda "clean" do ataque adaptativo (default: p95)

Define "indetectável em princípio": deslocamento de ativação do adversarial dentro
do percentil da variação clean-vs-clean. **p95** = mais difícil para o atacante
(nosso desfecho A5.4-a fica mais forte se alcançado); **p99** = mais permissivo,
resultado mais fraco. Reviewers preferirão p95.

**Decisão:** ☐ p95 ☐ p99

## D4 — ASR do ataque adaptativo: absoluto ou relativo (default: absoluto 0.5/0.2)

- A5.4-a (evasão) exige ASR ≥ **0.5** (flipa a maioria; baseline não-adaptativo: 0.762).
- A5.4-b (fracasso) exige ASR < **0.2** para todo λ (piso de ruído: ~4% de erro clean).
- Zona 0.2–0.5 é deliberada: nenhum gate dispara e reporta-se a curva de trade-off
  inteira (o resultado C&W clássico).
- Alternativa relativa: A5.4-a como "≥ ⅔ do ASR baseline" (=0.51 hoje) — mais
  robusta se o baseline mudar com PGD, mais difícil de comunicar.

**Decisão:** ☐ absoluto 0.5/0.2 ☐ relativo (⅔ / ¼ do baseline) ☐ outro: ____

## D5 — Teto de ε do atacante adaptativo (default: 0.032)

0.032 = topo do sweep H1 (onde FGSM ingênuo satura em AUC 1.0). Dar ao atacante
o mesmo orçamento em que a detecção ingênua é perfeita torna a evasão, se ocorrer,
mais impressionante; teto menor (0.012) restringe o espaço e enfraquece A5.4-b
("não conseguiu com orçamento pequeno" é resultado fraco).

**Decisão:** ☐ 
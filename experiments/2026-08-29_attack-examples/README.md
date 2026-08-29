# 2026-08-29_attack-examples — batches canônicos de exemplo (imagem original + cada ataque)

**Não é um experimento.** É o conjunto de exemplos preservado durante a limpeza de disco
de 2026-08-29 (ver `CLUSTER_NOTES.md` 2026-08-29), pra figuras de reports/artigos:
pares (imagem original, imagem perturbada) das **mesmas 32 fontes** sob cada família
de perturbação.

## Alinhamento (verificado por sha256 antes da cópia)

O `clean/batch_0.pt` era **byte-idêntico** em todos os experimentos de origem
(loader de train seedado, seed 42, batch 32) — inclusive no CW
(`2026-07-21_cw-attack/outputs/full/gen/attacks/clean/batch_0.pt`). Portanto o único
`examples/clean_batch_0.pt` daqui alinha, imagem a imagem (mesmo índice dentro do
batch), com **todos** os arquivos perturbados abaixo **e** com o batch_0 do CW
preservado in-loco.

sha256 do clean: `fcd931ecd97acd5a764c16349a9c140f49a24c4e33d50bdeb2a354be6ea6e740`.

O FGSM do seed42 (multiseed E1) era byte-idêntico ao `fgsm_eps0004` do sweep —
deduplicado (só o do sweep está aqui).

## Conteúdo (`examples/`, 22 arquivos, ~405 MB; batches salvos por `generate_attacks` — shape/espaço de normalização NÃO verificados aqui, conferir com um `torch.load` num nó de compute antes de plotar)

| Arquivo | Origem |
|---|---|
| `clean_batch_0.pt` | `2026-07-23_h2-matched-dx-multiseed/outputs/runs/seed42/work/atk_fgsm/attacks/clean/` |
| `stego_batch_0.pt` | idem, `stego/` (controle de perturbação, ASR≈0 — não chamar de ataque) |
| `benign_{gaussian_blur,gaussian_noise,jpeg_compression,random_dropout}_batch_0.pt` | idem, `atk_<fam>/attacks/benign_<fam>/` (matched-L2) |
| `fgsm_eps{0001..0032}_batch_0.pt` | `2026-06-23_corrected-rerun/outputs/h1_sweep/<eps>/attacks/attacks/fgsm/` (ε = 0.001–0.032) |
| `pgd_eps{0001..0032}_batch_0.pt` | `2026-07-02_pgd-h1h2/outputs/h1_sweep/<eps>/attacks/attacks/pgd/` |

CW não está duplicado aqui: os `gen/` completos de `2026-07-21_cw-attack` e
`2026-07-25_min-displacement-cw` foram preservados na limpeza (ataques caros de
regenerar, GPU-horas), e o clean deles alinha com o daqui.

`MANIFEST.sha256` cobre os 22 arquivos.

## Nota de versionamento

Os `.pt` (~405 MB) estão **no disco, não commitados** (decisão de tamanho pendente do
Breno — commitar dobra o footprint no /home via objects do git). README + MANIFEST
commitados. `.gitignore` do repo tem entrada apontando pra cá.

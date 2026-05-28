# Cluster pendencies

Append-only log of operational items that need human action (uncommitted pushes,
decisions to discuss with advisors, re-submissions etc). Convention from
`research-skills-claude/context/conventions.md`.

## 2026-05-28

- [x] ~~Decidir sobre `autoattack` em `requirements.txt`~~ — resolvido: Breno
  confirmou drop; commit local `d432816` ("env: drop unused autoattack pin").
  Origem: agente comentou a linha porque (a) `autoattack==0.1` não existe no
  PyPI e (b) o pacote não é importado em nenhum lugar do projeto. Fix
  desbloqueou o smoke setup no PCAD (job 788874 → 788975 OK).

- [ ] `git push` dos commits locais — agente não pushuga (CLAUDE.md guardrail 1).
  Commits a push:
  - `d432816` env: drop unused autoattack pin from requirements.txt
  - (próximo) docs: add CLUSTER_NOTES.md for operational tracking

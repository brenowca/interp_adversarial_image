# 2026-10-07 — P1 calibration cell

**Question.** Before freezing the P1 gate (`JOURNAL_V3.md`), does the proposed criterion
(AUC FGSM-vs-family ≤ 0.60 → "no adversarial premium") make sense: is it above the
noise floor at the band's n, and is the verdict fragile to the threshold value?

**Cell.** Single clean-vs-FGSM detector scores from `2026-07-22_collapse-e5`
(`outputs/collapse_table.csv`): mlp_10, rep `z`, seed 42, matched band
‖Δx‖ ∈ [1.8, 2.2]. This cell is already published (`main.tex` §6.1), so using it to
calibrate does not reveal any P1 confirmatory outcome. **It is excluded from the P1
confirmatory count.**

**Protocol.** AUC = P(score_FGSM > score_family) in the band; 95% CI by bootstrap over
source images (1000); null by permuting FGSM/family labels in the band (1000). CPU only,
local. No sbatch needed (reads one 0.5 MB CSV).

**Run.**
```
python -I experiments/2026-10-07_p1-calibration-cell/calibrate_plot.py \
  experiments/2026-07-22_collapse-e5/outputs/collapse_table.csv \
  experiments/2026-10-07_p1-calibration-cell/outputs/p1_calib.png \
  experiments/2026-10-07_p1-calibration-cell/outputs/metrics.json
```

## Results (source: `outputs/metrics.json`)

| Family | n in band | AUC | 95% CI | Null 5–95% |
|---|---|---|---|---|
| gaussian noise | 302 | 0.511 | 0.464–0.559 | 0.458–0.542 |
| gaussian blur | 212 | 0.910 | 0.879–0.936 | 0.452–0.544 |
| jpeg | 250 | 0.861 | 0.826–0.892 | 0.457–0.546 |
| dropout | 298 | 0.774 | 0.735–0.812 | 0.461–0.537 |

FGSM n in band: 230.

**Reading (for the freeze decision, not a paper claim).**
- 0.60 sits just above the permutation null's 95th percentile (≈ 0.54), and CI half-widths are ≈ 0.04–0.05.
- The verdict is not threshold-fragile in this cell: any threshold in ≈ (0.52, 0.77) gives the same split. Only noise is "no premium".
- Scores are near-binary, piling up near 0 and 1. AUC is effectively comparing alarm rates, so an alarm-rate metric is a useful secondary readout.
- These observations led to the CI three-band rule and the alarm-rate secondary in `JOURNAL_V3.md` P1.

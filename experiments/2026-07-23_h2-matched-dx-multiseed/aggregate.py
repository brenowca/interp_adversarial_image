#!/usr/bin/env python3
"""Aggregate the multi-seed E1 replication → multiseed_summary.csv + multiseed_verdict.json.

Reads outputs/runs/seed*/metrics.json only (KB-scale; safe on the login node).
Population std (ddof=0), same convention as 2026-07-02_gap-robustness.

Pre-registered expectation (README, written before running), gate layers mlp_10 AND
mlp_11:
  REPLICA — mean(gap_z)+2std < 0.05 AND mean(gap_x)+2std < 0.05 in BOTH layers;
  REVERTE — mean(gap_z)−2std > 0.05 in EITHER layer;
  else AMBIGUO.
A z cell (layer × seed) is valid only if that seed's SAE has FVE ≥ 0.9 at that layer;
invalid cells are excluded from mean/std but reported in z_invalid_seeds. Fewer than
2 valid z seeds at a gate layer → the z half is not evaluable → AMBIGUO.
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

EXP = Path(__file__).resolve().parent
THRESH = 0.05
GATE_LAYERS = ["mlp_10", "mlp_11"]


def mean_std(xs: list[float]) -> tuple[float, float, int]:
    n = len(xs)
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0
    return m, sd, n


def main() -> None:
    files = sorted(glob.glob(str(EXP / "outputs/runs/seed*/metrics.json")))
    if not files:
        raise SystemExit(f"No per-seed metrics.json under {EXP}/outputs/runs/")
    per_seed = {}
    for fp in files:
        m = json.loads(Path(fp).read_text())
        per_seed[int(m["seed"])] = m
    seeds = sorted(per_seed)
    print(f"seeds found: {seeds}")

    layers: list[str] = []
    for m in per_seed.values():
        for L in m["per_layer"]:
            if L not in layers:
                layers.append(L)

    rows = []
    stats: dict = {}   # (layer, rep) -> {mean, std, n, plus2, minus2, invalid}
    for layer in layers:
        for rep in ("x", "z"):
            gaps, invalid = [], []
            for s in seeds:
                pl = per_seed[s]["per_layer"].get(layer)
                if not pl or not pl.get(f"gap_{rep}"):
                    invalid.append(s)
                    continue
                if rep == "z" and not pl["fve_ok"]:
                    invalid.append(s)   # SAE failed FVE gate → z cell invalid
                    continue
                gaps.append(pl[f"gap_{rep}"]["gap"])
            if not gaps:
                stats[(layer, rep)] = {"n": 0, "invalid": invalid}
                rows.append({"layer": layer, "rep": rep, "n_seeds": 0,
                             "gap_mean": "", "gap_std": "",
                             "gap_mean_plus_2std": "", "gap_mean_minus_2std": "",
                             "z_invalid_seeds": ";".join(map(str, invalid)),
                             "verdict": "no-valid-cells"})
                continue
            m, sd, n = mean_std(gaps)
            plus2, minus2 = m + 2 * sd, m - 2 * sd
            stats[(layer, rep)] = {"mean": m, "std": sd, "n": n,
                                   "plus2": plus2, "minus2": minus2, "invalid": invalid}
            if layer in GATE_LAYERS:
                if rep == "z":
                    verdict = ("reverte-cond-met" if minus2 > THRESH
                               else "replica-part" if plus2 < THRESH else "ambiguous")
                else:
                    verdict = "replica-part" if plus2 < THRESH else "ambiguous"
                if n < 2:
                    verdict = "not-evaluable(<2 seeds)"
            else:
                verdict = "n/a (non-gate layer)"
            rows.append({"layer": layer, "rep": rep, "n_seeds": n,
                         "gap_mean": round(m, 4), "gap_std": round(sd, 4),
                         "gap_mean_plus_2std": round(plus2, 4),
                         "gap_mean_minus_2std": round(minus2, 4),
                         "z_invalid_seeds": ";".join(map(str, invalid)),
                         "verdict": verdict})

    out_csv = EXP / "outputs/multiseed_summary.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ---- overall verdict vs the pre-registered expectation ----
    reasons, reverte, evaluable = [], False, True
    for layer in GATE_LAYERS:
        for rep in ("z", "x"):
            st = stats.get((layer, rep), {})
            if st.get("n", 0) < 2:
                evaluable = False
                reasons.append(f"{layer}/{rep}: <2 valid seeds (invalid={st.get('invalid')})")
                continue
            reasons.append(f"{layer}/{rep}: mean={st['mean']:+.4f} std={st['std']:.4f} "
                           f"+2std={st['plus2']:+.4f} −2std={st['minus2']:+.4f} n={st['n']}")
            if rep == "z" and st["minus2"] > THRESH:
                reverte = True
    replica = evaluable and all(
        stats[(L, r)]["plus2"] < THRESH for L in GATE_LAYERS for r in ("z", "x"))
    verdict = "REVERTE" if reverte else ("REPLICA" if replica else "AMBIGUO")

    sanity = {s: {"matched_dx_ok": per_seed[s]["matched_dx_ok"],
                  "clean_alignment_ok": per_seed[s]["sanity"]["clean_alignment_ok"],
                  "labels_align_ok": per_seed[s]["sanity"]["labels_align_ok"],
                  "asr_fgsm": per_seed[s]["sanity"]["asr_fgsm"],
                  "fve_mlp_10": per_seed[s]["per_layer"].get("mlp_10", {}).get("fve"),
                  "fve_mlp_11": per_seed[s]["per_layer"].get("mlp_11", {}).get("fve")}
              for s in seeds}

    out_json = EXP / "outputs/multiseed_verdict.json"
    out_json.write_text(json.dumps({
        "verdict": verdict,
        "threshold": THRESH,
        "gate_layers": GATE_LAYERS,
        "n_seeds_found": len(seeds),
        "seeds": seeds,
        "reasons": reasons,
        "sanity_per_seed": sanity,
        "expectation": ("REPLICA: mean(gap_z)+2std<0.05 AND mean(gap_x)+2std<0.05 at "
                        "mlp_10 AND mlp_11; REVERTE: mean(gap_z)-2std>0.05 at either; "
                        "else AMBIGUO (pre-registered in README before running)"),
    }, indent=2))

    print(f"\nwrote {out_csv}")
    print(f"wrote {out_json}")
    print(f"\n=== VERDICT vs pre-registered expectation: {verdict} ===")
    for r in reasons:
        print("  " + r)


if __name__ == "__main__":
    main()

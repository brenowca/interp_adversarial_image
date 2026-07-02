#!/usr/bin/env python3
"""Fase 5.3 aggregator. Reads the per-cell CSVs (outputs/cells/cell_<eps>_seed<seed>.csv)
and applies the FROZEN gate G5.3 to the x-vs-z gap:

  gap_z − 2·std(gap_z) > 0.05  in ε ∈ {0.002, 0.004},  in ≥2 layers (mlp_0/6/10),  ≥5 seeds.

Anti-condition: if the gap in **logit(AUC)** scale on `x` is compatible (CIs overlap)
with `z`, the "SAE amplifies specificity" reading is forbidden.

gap(eps,seed,layer,rep) = AUC(clean_vs_fgsm) − max_family AUC(clean_vs_benign_*).
Writes outputs/gap_robustness_summary.csv and prints the verdict.
"""
from __future__ import annotations

import csv
import glob
import math
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parent
CELLS = EXP / "outputs/cells"
GATE_THRESH = 0.05
MIN_LAYERS = 2
MIN_SEEDS = 5


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0
    return m, sd, n


def main() -> None:
    # gaps[(eps,layer,rep)] = {seed: gap}; logit_gaps likewise
    gaps = defaultdict(dict)
    lgaps = defaultdict(dict)
    files = sorted(glob.glob(str(CELLS / "cell_*.csv")))
    if not files:
        raise SystemExit(f"No cell CSVs under {CELLS}")

    # per (eps,seed,layer,rep): collect fgsm AUC + benign AUCs
    bucket = defaultdict(lambda: {"fgsm": None, "benign": []})
    for fp in files:
        for r in csv.DictReader(open(fp)):
            key = (r["eps"], r["seed"], r["layer"], r["representation"])
            auc = float(r["roc_auc"])
            task = r["task"]
            if task == "clean_vs_fgsm":
                bucket[key]["fgsm"] = auc
            elif task.startswith("clean_vs_benign_"):
                bucket[key]["benign"].append(auc)

    for (eps, seed, layer, rep), d in bucket.items():
        if d["fgsm"] is None or not d["benign"]:
            continue
        mb = max(d["benign"])
        gaps[(eps, layer, rep)][seed] = d["fgsm"] - mb
        lgaps[(eps, layer, rep)][seed] = logit(d["fgsm"]) - logit(mb)

    # summary rows
    rows = []
    for (eps, layer, rep), sd in sorted(gaps.items()):
        gm, gs, n = mean_std(list(sd.values()))
        lm, ls, _ = mean_std(list(lgaps[(eps, layer, rep)].values()))
        rows.append({
            "eps": eps, "layer": layer, "rep": rep, "n_seeds": n,
            "gap_mean": round(gm, 4), "gap_std": round(gs, 4),
            "gap_minus_2std": round(gm - 2 * gs, 4),
            "logit_gap_mean": round(lm, 4), "logit_gap_std": round(ls, 4),
        })

    out = EXP / "outputs/gap_robustness_summary.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ---- G5.3 verdict (rep = z) ----
    print("=== gap_z (mean ± std) per (ε, layer); gate: gap−2·std > %.2f ===" % GATE_THRESH)
    z = {(r["eps"], r["layer"]): r for r in rows if r["rep"] == "z"}
    epsset = sorted({e for e, _ in z})
    pass_by_eps = {}
    for eps in epsset:
        layers_pass = []
        for (e, layer), r in sorted(z.items()):
            if e != eps:
                continue
            ok = (r["gap_minus_2std"] > GATE_THRESH) and (r["n_seeds"] >= MIN_SEEDS)
            layers_pass.append((layer, ok, r))
            print(f"  ε={eps} {layer:6s} gap_z={r['gap_mean']:+.3f}±{r['gap_std']:.3f} "
                  f"(−2std={r['gap_minus_2std']:+.3f}) n={r['n_seeds']} {'PASS' if ok else 'fail'}")
        pass_by_eps[eps] = sum(1 for _, ok, _ in layers_pass if ok)

    g53 = all(pass_by_eps.get(e, 0) >= MIN_LAYERS for e in ("0002", "0004"))
    print(f"\nG5.3: ≥{MIN_LAYERS} layers pass per eps → "
          + " ".join(f"ε={e}:{pass_by_eps.get(e,0)}layers" for e in epsset)
          + f"  ⇒ {'PASS' if g53 else 'FAIL'}")

    # ---- anti-condition: logit gap x vs z compatible? ----
    print("\n=== anti-condition (logit scale): is gap_x compatible with gap_z? ===")
    x = {(r["eps"], r["layer"]): r for r in rows if r["rep"] == "x"}
    forbid_any = False
    for (eps, layer), rz in sorted(z.items()):
        rx = x.get((eps, layer))
        if not rx:
            continue
        dz, sz = rz["logit_gap_mean"], rz["logit_gap_std"]
        dx, sx = rx["logit_gap_mean"], rx["logit_gap_std"]
        compat = abs(dz - dx) < 2 * (sz ** 2 + sx ** 2) ** 0.5
        forbid_any = forbid_any or compat
        print(f"  ε={eps} {layer:6s} logit_gap_z={dz:+.3f}±{sz:.3f}  logit_gap_x={dx:+.3f}±{sx:.3f}"
              f"  {'COMPATIBLE → SAE-amplifies FORBIDDEN' if compat else 'z>x distinct'}")
    print(f"\nSAE-amplifies-specificity reading: "
          f"{'FORBIDDEN somewhere (see above)' if forbid_any else 'allowed (z distinct from x in logit everywhere)'}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

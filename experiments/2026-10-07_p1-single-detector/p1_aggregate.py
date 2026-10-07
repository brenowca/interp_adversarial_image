#!/usr/bin/env python3
"""JOURNAL_V3 P1 step 4–5 — aggregate per-cell outputs into the gate.

Reads every cell written by ``collapse_driver.py`` under ``--cells-dir``
(``seed<S>_<layer>_<rep>/{p1_cell.csv, collapse_table.csv}``) and emits:

  * ``p1_cells.csv``      one row per layer × seed × rep × family (step 4).
  * ``p1_layer_agg.csv``  seed-aggregated verdict per layer × rep × family.
  * ``p1_gate.json``      consistency per family, branch per rep, x/z reading-table row,
                          completeness, and the rules exactly as implemented.

Rules (JOURNAL_V3 §3 + the pre-results amendment of 2026-10-07):
  * A cell verdict is one of no-premium / premium / inconclusive / insufficient /
    invalid-SAE (the last two are "not a verdict").
  * (ii) Seed aggregation per layer × rep × family uses only the seeds whose cell has a
    verdict; fewer than MIN_SEEDS (3) such seeds → ``insufficient``. Otherwise the
    seed-mean AUC with a 95% CI from a bootstrap over seeds × sources (seeds resampled
    with replacement, then source images within each drawn seed, same source-weighting
    as the cell bootstrap), and the three-band verdict on that CI.
  * Consistency of a family = a verdict v reached in ≥ 4/6 layers (seed-aggregated)
    AND in ≥ 4/5 seeds at mlp_10. Insufficient / invalid-SAE / missing count against.
    (iii) For ``z`` only the mlp_10 seed criterion applies (z gated at mlp_10 only).
  * Branches (per rep): A = every family consistent no-premium; B = noise consistent
    no-premium and every other family consistent with a verdict ≠ no-premium;
    C = some family without a consistent verdict; otherwise ``unlisted`` (a consistent
    pattern the plan does not name — flagged, not mapped).
  * The gate is ``not reached`` while any gated cell is missing.

Pure aggregation over on-disk CSVs; CPU-only; no detector is fit here.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "collapse_driver", REPO_ROOT / "experiments/2026-07-22_collapse-e5/collapse_driver.py")
drv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(drv)

LAYERS = ["mlp_0", "mlp_3", "mlp_6", "mlp_9", "mlp_10", "mlp_11"]
SEEDS = [42, 43, 44, 45, 46]
REPS = ["x", "z"]
BENIGN = drv.BENIGN
NOISE = "benign_gaussian_noise"
VERDICTS = ("no-premium", "premium", "inconclusive")   # actual verdicts
MIN_SEEDS = 3          # amendment (ii)
MIN_LAYERS = 4         # ≥ 4/6 layers
MIN_SEEDS_MLP10 = 4    # ≥ 4/5 seeds at mlp_10
CONSISTENCY_LAYER = "mlp_10"
BRANCH_STRENGTH = {"A": 3, "B": 2, "C": 1}


def hb(msg: str) -> None:
    print(f"===[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _weighted_auc(a, wa, b, wb):
    return drv._auc(np.repeat(a, wa), np.repeat(b, wb))


def seed_aggregate(per_seed: dict, n_boot: int = 1000, rng_seed: int = 0) -> dict:
    """per_seed: {seed: {"verdict", "auc", "fg": (scores, sources), "fb": (scores, sources),
    "sources": band source ids}}. Returns the seed-aggregated cell (amendment ii)."""
    ok = sorted(s for s, c in per_seed.items() if c["verdict"] in VERDICTS)
    out = {"seeds_with_verdict": ok, "n_seeds": len(ok)}
    if len(ok) < MIN_SEEDS:
        return {**out, "auc_mean": None, "lo": None, "hi": None, "verdict": "insufficient"}
    rng = np.random.default_rng(rng_seed)
    boots = []
    for _ in range(n_boot):
        vals = []
        for s in rng.choice(ok, len(ok)):
            c = per_seed[int(s)]
            draw = pd.Series(rng.choice(c["sources"], len(c["sources"]))).value_counts()
            (fs, fsrc), (bs, bsrc) = c["fg"], c["fb"]
            w1 = pd.Series(fsrc).map(draw).fillna(0).astype(int).to_numpy()
            w2 = pd.Series(bsrc).map(draw).fillna(0).astype(int).to_numpy()
            vals.append(_weighted_auc(fs, w1, bs, w2))
        boots.append(np.nanmean(vals))
    lo, hi = float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))
    # n checks were already applied per seed (insufficient seeds excluded), so the
    # aggregated verdict only applies the three CI bands.
    return {**out, "auc_mean": float(np.mean([per_seed[s]["auc"] for s in ok])),
            "lo": lo, "hi": hi, "verdict": drv.p1_verdict(drv.P1_MIN_N, drv.P1_MIN_N, lo, hi)}


def consistent_verdict(rep: str, layer_verdicts: dict, mlp10_seed_verdicts: dict):
    """The verdict v meeting the consistency rule, or None. Missing entries count
    against (denominators fixed at 6 layers / 5 seeds)."""
    for v in VERDICTS:
        seeds_ok = sum(mlp10_seed_verdicts.get(s) == v for s in SEEDS) >= MIN_SEEDS_MLP10
        if rep == "z":                       # amendment (iii): mlp_10 only
            layers_ok = True
        else:
            layers_ok = sum(layer_verdicts.get(l) == v for l in LAYERS) >= MIN_LAYERS
        if seeds_ok and layers_ok:
            return v
    return None


def branch(consistency: dict) -> str:
    """consistency: {family: verdict or None} → A / B / C / unlisted."""
    if any(consistency[f] is None for f in BENIGN):
        return "C"
    if all(consistency[f] == "no-premium" for f in BENIGN):
        return "A"
    if consistency[NOISE] == "no-premium" and all(
            consistency[f] != "no-premium" for f in BENIGN if f != NOISE):
        return "B"
    return "unlisted"


def reading_row(bx: str, bz: str) -> str:
    """x/z reading table (JOURNAL_V3 §3), evaluated in the table's row order."""
    if bx == "B" and bz == "B":
        return "B/B: claim holds regardless of representation (strongest)"
    if bx == "B":
        return "x=B, z≠B: headline from x; z discrepancy reported as a finding"
    if bz == "B":
        return "x≠B, z=B: claim holds only in SAE latent space (weaker)"
    if bx == bz:
        return f"same ({bx}): the common branch holds for both representations"
    if bx in BRANCH_STRENGTH and bz in BRANCH_STRENGTH:
        weaker = min((bx, bz), key=BRANCH_STRENGTH.get)
        return f"other: headline uses the weaker branch ({weaker}); both reported"
    return f"other with an unlisted branch (x={bx}, z={bz}): flag to Breno"


def load_cells(cells_dir: Path) -> tuple[pd.DataFrame, dict]:
    rows, tables = [], {}
    for d in sorted(cells_dir.glob("seed*_mlp_*_[xz]")):
        if not (d / "p1_cell.csv").exists():
            continue
        c = pd.read_csv(d / "p1_cell.csv")
        rows.append(c)
        key = (int(c.seed.iloc[0]), c.layer.iloc[0], c.rep.iloc[0])
        tables[key] = pd.read_csv(d / "collapse_table.csv")
    cells = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return cells, tables


def per_seed_inputs(cells: pd.DataFrame, tables: dict, layer: str, rep: str, fam: str) -> dict:
    out = {}
    sub = cells[(cells.layer == layer) & (cells.rep == rep) & (cells.family == fam)]
    for r in sub.itertuples():
        t = tables[(int(r.seed), layer, rep)]
        band = t[(t.dx_norm >= r.band_lo) & (t.dx_norm <= r.band_hi)]
        fg, fb = band[band.family == "fgsm"], band[band.family == fam]
        out[int(r.seed)] = {"verdict": r.verdict, "auc": float(r.auc),
                            "fg": (fg.score.to_numpy(), fg.source_idx.to_numpy()),
                            "fb": (fb.score.to_numpy(), fb.source_idx.to_numpy()),
                            "sources": band.source_idx.unique()}
    return out


def aggregate(cells: pd.DataFrame, tables: dict, n_boot: int = 1000) -> tuple[pd.DataFrame, dict]:
    present = set(zip(cells.seed.astype(int), cells.layer, cells.rep)) if len(cells) else set()
    missing = {rep: [f"seed{s}_{l}" for s in SEEDS for l in LAYERS
                     if (rep == "x" or l in drv.Z_GATED_LAYERS) and (s, l, rep) not in present]
               for rep in REPS}
    agg_rows, gate = [], {"rules": __doc__, "reps": {}}
    for rep in REPS:
        cons, detail = {}, {}
        for fam in BENIGN:
            layer_v = {}
            for layer in LAYERS:
                a = seed_aggregate(per_seed_inputs(cells, tables, layer, rep, fam), n_boot)
                gated = rep == "x" or layer in drv.Z_GATED_LAYERS
                agg_rows.append({"rep": rep, "layer": layer, "family": fam, "gated": gated,
                                 "n_seeds_with_verdict": a["n_seeds"],
                                 "seeds_with_verdict": " ".join(map(str, a["seeds_with_verdict"])),
                                 "auc_seed_mean": a["auc_mean"], "ci_lo": a["lo"],
                                 "ci_hi": a["hi"], "verdict": a["verdict"]})
                layer_v[layer] = a["verdict"]
            sub = cells[(cells.layer == CONSISTENCY_LAYER) & (cells.rep == rep) & (cells.family == fam)]
            seed_v = {int(r.seed): r.verdict for r in sub.itertuples()}
            cons[fam] = consistent_verdict(rep, layer_v, seed_v)
            detail[fam] = {"layer_verdicts": layer_v, "mlp_10_seed_verdicts": seed_v,
                           "consistent_verdict": cons[fam]}
        complete = not missing[rep]
        gate["reps"][rep] = {"complete": complete, "missing_gated_cells": missing[rep],
                             "families": detail,
                             "branch": branch(cons) if complete else "not reached (incomplete)"}
    bx, bz = gate["reps"]["x"]["branch"], gate["reps"]["z"]["branch"]
    gate["reading_table"] = (reading_row(bx, bz)
                             if gate["reps"]["x"]["complete"] and gate["reps"]["z"]["complete"]
                             else "not reached (incomplete)")
    return pd.DataFrame(agg_rows), gate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cells, tables = load_cells(Path(args.cells_dir))
    hb(f"loaded {len(tables)} cells from {args.cells_dir}")
    cells.to_csv(out / "p1_cells.csv", index=False)
    agg, gate = aggregate(cells, tables, args.n_boot)
    agg.to_csv(out / "p1_layer_agg.csv", index=False)
    gate["n_cells"] = len(tables)
    gate["elapsed_s"] = round(time.time() - t0, 1)
    (out / "p1_gate.json").write_text(json.dumps(gate, indent=2))
    for rep in REPS:
        hb(f"rep={rep} branch={gate['reps'][rep]['branch']} "
           f"missing={len(gate['reps'][rep]['missing_gated_cells'])}")
    hb(f"reading table: {gate['reading_table']}")
    hb(f"DONE → {out}")


if __name__ == "__main__":
    main()

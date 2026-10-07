"""Contract for JOURNAL_V3 P1 + its pre-results amendment (2026-10-07), on synthetic data.

(i)   "insufficient" is per layer × seed × rep × family.
(ii)  seed aggregation uses only seeds with a verdict; < 3 such seeds → insufficient;
      insufficient layers count against "≥ 4/6".
(iii) z with a failing SAE → "invalid-SAE"; z gated at mlp_10 only (≥ 4/5 seeds).
Plus: branches A/B/C, the x/z reading table, and an end-to-end driver run.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
DRIVER = REPO / "experiments/2026-07-22_collapse-e5/collapse_driver.py"
AGG = REPO / "experiments/2026-10-07_p1-single-detector/p1_aggregate.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


drv = _load("collapse_driver", DRIVER)
agg = _load("p1_aggregate", AGG)
FAMS = drv.BENIGN
NOISE = "benign_gaussian_noise"


# ---------- cell level: verdict bands, (i), (iii) ----------

def test_verdict_bands():
    assert drv.p1_verdict(150, 150, 0.40, 0.55) == "no-premium"
    assert drv.p1_verdict(150, 150, 0.40, 0.60) == "no-premium"      # CI hi ≤ 0.60
    assert drv.p1_verdict(150, 150, 0.61, 0.90) == "premium"
    assert drv.p1_verdict(150, 150, 0.60, 0.90) == "inconclusive"    # lo must be > 0.60
    assert drv.p1_verdict(99, 150, 0.40, 0.55) == "insufficient"
    assert drv.p1_verdict(150, 99, 0.61, 0.90) == "insufficient"


def _table(n_fam, rng, shift=None):
    """Synthetic collapse table: fgsm + 4 benigns, dx in-band for the first n_fam[f]."""
    rows = []
    for s in range(400):
        rows.append({"source_idx": s, "family": "fgsm", "layer": "mlp_10",
                     "dx_norm": 2.0, "score": rng.normal(0.9, 0.05)})
    for f in FAMS:
        for s in range(400):
            rows.append({"source_idx": s, "family": f, "layer": "mlp_10",
                         "dx_norm": 2.0 if s < n_fam[f] else 9.0,
                         "score": rng.normal((shift or {}).get(f, 0.9), 0.05)})
    return pd.DataFrame(rows)


def test_insufficient_is_per_family():
    rng = np.random.default_rng(1)
    n = {f: 300 for f in FAMS}
    n[NOISE] = 50                                    # only noise short of n
    p1 = drv.p1_cell_stats(_table(n, rng), 1.0, 3.0, rng.normal(0.1, 0.05, 400), n_boot=50)
    v = {f: r["verdict"] for f, r in p1["families"].items()}
    assert v[NOISE] == "insufficient"
    assert all(v[f] != "insufficient" for f in FAMS if f != NOISE)


def _p1(verdicts):
    return {"families": {f: {"verdict": v} for f, v in verdicts.items()}}


def test_amendment_z_unhealthy_is_invalid_sae_but_insufficient_stays():
    p1 = drv.apply_amendment(_p1({FAMS[0]: "premium", FAMS[1]: "insufficient"}),
                             "z", "mlp_6", health_ok=False)
    assert p1["families"][FAMS[0]]["verdict"] == "invalid-SAE"
    assert p1["families"][FAMS[1]]["verdict"] == "insufficient"
    assert p1["gated"] is False                        # z gated at mlp_10 only


def test_amendment_z_unknown_health_is_invalid():
    p1 = drv.apply_amendment(_p1({FAMS[0]: "premium"}), "z", "mlp_10", health_ok=None)
    assert p1["families"][FAMS[0]]["verdict"] == "invalid-SAE"


def test_amendment_x_untouched_and_gated_everywhere():
    for layer in agg.LAYERS:
        p1 = drv.apply_amendment(_p1({FAMS[0]: "premium"}), "x", layer, health_ok=False)
        assert p1["families"][FAMS[0]]["verdict"] == "premium" and p1["gated"] is True


def test_amendment_z_mlp10_healthy_gated():
    p1 = drv.apply_amendment(_p1({FAMS[0]: "no-premium"}), "z", "mlp_10", health_ok=True)
    assert p1["families"][FAMS[0]]["verdict"] == "no-premium" and p1["gated"] is True


def test_sae_ok_rule():
    assert drv.sae_ok({"fve": 0.9, "dead": 0.30}) is True
    assert drv.sae_ok({"fve": 0.89, "dead": 0.0}) is False
    assert drv.sae_ok({"fve": 0.95, "dead": 0.31}) is False
    assert drv.sae_ok(None) is None


# ---------- (ii) seed aggregation ----------

def _seed_cell(verdict, rng, mu_fg=0.9, mu_fb=0.5, n=200):
    src = np.arange(n)
    return {"verdict": verdict, "auc": 0.0,
            "fg": (rng.normal(mu_fg, 0.1, n), src), "fb": (rng.normal(mu_fb, 0.1, n), src),
            "sources": src}


def test_seed_aggregate_needs_three_seeds_with_verdict():
    rng = np.random.default_rng(0)
    cells = {42: _seed_cell("premium", rng), 43: _seed_cell("premium", rng),
             44: _seed_cell("insufficient", rng), 45: _seed_cell("invalid-SAE", rng)}
    a = agg.seed_aggregate(cells, n_boot=20)
    assert a["n_seeds"] == 2 and a["verdict"] == "insufficient"
    assert a["seeds_with_verdict"] == [42, 43]


def test_seed_aggregate_uses_only_seeds_with_verdict():
    rng = np.random.default_rng(0)
    cells = {s: _seed_cell("premium", rng) for s in (42, 43, 44)}
    for s in cells:
        cells[s]["auc"] = drv._auc(cells[s]["fg"][0], cells[s]["fb"][0])
    cells[45] = _seed_cell("insufficient", rng, mu_fg=0.5, mu_fb=0.9)   # would drag AUC down
    cells[45]["auc"] = 0.0
    a = agg.seed_aggregate(cells, n_boot=100)
    assert a["seeds_with_verdict"] == [42, 43, 44]
    assert a["auc_mean"] > 0.95 and a["lo"] > 0.6 and a["verdict"] == "premium"
    assert a["lo"] <= a["auc_mean"] <= a["hi"] + 1e-9


def test_seed_aggregate_deterministic():
    rng = np.random.default_rng(3)
    cells = {s: _seed_cell("inconclusive", rng, mu_fb=0.85) for s in (42, 43, 44, 45)}
    for s in cells:
        cells[s]["auc"] = drv._auc(cells[s]["fg"][0], cells[s]["fb"][0])
    assert agg.seed_aggregate(cells, n_boot=50) == agg.seed_aggregate(cells, n_boot=50)


def test_seed_aggregate_no_premium_when_indistinguishable():
    rng = np.random.default_rng(5)
    cells = {s: _seed_cell("no-premium", rng, mu_fg=0.9, mu_fb=0.9, n=400) for s in agg.SEEDS}
    for s in cells:
        cells[s]["auc"] = drv._auc(cells[s]["fg"][0], cells[s]["fb"][0])
    a = agg.seed_aggregate(cells, n_boot=200)
    assert a["hi"] <= 0.60 and a["verdict"] == "no-premium"


# ---------- consistency, branches, reading table ----------

L, S = agg.LAYERS, agg.SEEDS


def test_consistency_x_needs_4_of_6_layers_and_4_of_5_seeds():
    lv = {l: "no-premium" for l in L}
    sv = {s: "no-premium" for s in S}
    assert agg.consistent_verdict("x", lv, sv) == "no-premium"
    # mlp_0, mlp_3 insufficient → still 4/6 → consistent
    lv2 = {**lv, "mlp_0": "insufficient", "mlp_3": "insufficient"}
    assert agg.consistent_verdict("x", lv2, sv) == "no-premium"
    # plus one more layer off → 3/6 → not consistent (insufficient counts against)
    assert agg.consistent_verdict("x", {**lv2, "mlp_6": "inconclusive"}, sv) is None
    # seeds: 3/5 at mlp_10 → not consistent; missing seeds count against
    assert agg.consistent_verdict("x", lv, {42: "no-premium", 43: "no-premium",
                                            44: "no-premium"}) is None


def test_consistency_z_is_mlp10_seeds_only():
    lv = {l: "invalid-SAE" for l in L}               # other layers irrelevant for z
    assert agg.consistent_verdict("z", lv, {s: "premium" for s in S}) == "premium"
    sv = {**{s: "premium" for s in S}, 45: "inconclusive", 46: "insufficient"}
    assert agg.consistent_verdict("z", lv, sv) is None


def test_branches():
    others = [f for f in FAMS if f != NOISE]
    assert agg.branch({f: "no-premium" for f in FAMS}) == "A"
    assert agg.branch({NOISE: "no-premium", **{f: "premium" for f in others}}) == "B"
    assert agg.branch({NOISE: "no-premium", others[0]: "inconclusive",
                       **{f: "premium" for f in others[1:]}}) == "B"
    assert agg.branch({NOISE: "no-premium", others[0]: None,
                       **{f: "premium" for f in others[1:]}}) == "C"
    assert agg.branch({f: "premium" for f in FAMS}) == "unlisted"
    assert agg.branch({NOISE: "no-premium", others[0]: "no-premium",
                       **{f: "premium" for f in others[1:]}}) == "unlisted"


def test_reading_table():
    assert agg.reading_row("B", "B").startswith("B/B")
    assert agg.reading_row("B", "C").startswith("x=B, z≠B")
    assert agg.reading_row("C", "B").startswith("x≠B, z=B")
    assert agg.reading_row("C", "C").startswith("same (C)")
    assert "weaker branch (C)" in agg.reading_row("A", "C")
    assert "flag" in agg.reading_row("A", "unlisted")


def test_gate_not_reached_when_cells_missing():
    rng = np.random.default_rng(0)
    rows, tables = [], {}
    for l in L:
        for rep in ("x", "z"):
            t = _table({f: 300 for f in FAMS}, rng)
            tables[(42, l, rep)] = t
            for f in FAMS:
                rows.append({"layer": l, "seed": 42, "rep": rep, "family": f,
                             "band_lo": 1.0, "band_hi": 3.0, "auc": 0.5,
                             "verdict": "inconclusive"})
    agg_df, gate = agg.aggregate(pd.DataFrame(rows), tables, n_boot=10)
    assert gate["reps"]["x"]["branch"] == "not reached (incomplete)"
    assert len(gate["reps"]["x"]["missing_gated_cells"]) == 4 * 6     # seeds 43–46 × 6 layers
    assert gate["reps"]["z"]["missing_gated_cells"] == [f"seed{s}_mlp_10" for s in (43, 44, 45, 46)]
    assert set(agg_df.verdict) == {"insufficient"}                      # 1 seed < 3
    assert gate["reading_table"] == "not reached (incomplete)"


# ---------- end to end: driver on a synthetic seed, then the aggregator ----------

def _write_synthetic_cell_inputs(d: Path, layer: str, healthy: bool):
    rng = np.random.default_rng(7)
    n, D = 300, 12
    lbl = rng.integers(0, 10, n)
    clean = rng.normal(0, 1, (n, D))
    fams = {"clean": clean, "fgsm": clean + rng.normal(0.8, 0.3, (n, D))}
    for f in FAMS:
        fams[f] = clean + rng.normal(0.8 if f == NOISE else 0.1, 0.3, (n, D))
    torch.save({"labels": {f: torch.tensor(lbl) for f in fams}, "file_order": None,
                "x": {f: torch.tensor(v, dtype=torch.float32) for f, v in fams.items()},
                "z": {f: torch.tensor(np.maximum(v, 0), dtype=torch.float32)
                      for f, v in fams.items()}}, d / f"reps_{layer}.pt")
    rows = []
    for f in ["fgsm"] + FAMS:
        dx = np.linalg.norm(fams[f] - clean, axis=1)
        for s in range(n):
            rows.append({"source_idx": s, "family": f, "eps": "", "layer": layer,
                         "dx_norm": float(dx[s]), "x_clean_norm": 1.0, "label": int(lbl[s])})
    pd.DataFrame(rows).to_csv(d / "displacement.csv", index=False)
    (d / "sae_health.json").write_text(json.dumps(
        {"reconstruction_fve": 0.95 if healthy else 0.7, "dead_feature_fraction": 0.05,
         "L0_mean": 100.0}))
    (d / "JOURNAL.md").write_text("## 3. P1 — x\n\n**Freeze:  [FROZEN 2026-10-07 by Breno]**\n")


@pytest.mark.parametrize("rep,layer,healthy", [("x", "mlp_6", False), ("z", "mlp_6", False),
                                               ("z", "mlp_10", True)])
def test_driver_end_to_end_synthetic(tmp_path, rep, layer, healthy):
    _write_synthetic_cell_inputs(tmp_path, layer, healthy)
    out = tmp_path / f"seed99_{layer}_{rep}"
    r = subprocess.run([sys.executable, str(DRIVER), "--layer", layer, "--rep", rep,
                        "--seed", "99", "--band", "iqr",
                        "--reps-pt", str(tmp_path / f"reps_{layer}.pt"),
                        "--displacement-csv", str(tmp_path / "displacement.csv"),
                        "--sae-health", str(tmp_path / "sae_health.json"),
                        "--journal", str(tmp_path / "JOURNAL.md"),
                        "--n-boot", "20", "--out", str(out)],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    m = json.loads((out / "metrics.json").read_text())
    assert m["sanity"]["label_alignment_ok"] and m["sanity"]["dx_label_join_ok"]
    assert m["sanity"]["fold_replication_ok"]
    cell = pd.read_csv(out / "p1_cell.csv")
    assert set(cell.family) == set(FAMS) and len(cell) == 4
    if rep == "z" and not healthy:
        assert set(cell.verdict) <= {"invalid-SAE", "insufficient"}
        assert not cell.gated.any()
    else:
        assert "invalid-SAE" not in set(cell.verdict) and cell.gated.all()
    # the aggregator reads what the driver wrote
    cells, tables = agg.load_cells(tmp_path)
    assert (99, layer, rep) in tables and len(cells) == 4

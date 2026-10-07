"""P1 calibration cell: single clean-vs-FGSM detector scores (collapse-e5, mlp_10, z, seed 42)
in the matched band. Outcome-blind w.r.t. other layers/seeds/reps: this cell is already
published (main.tex §6.1) and is EXCLUDED from the P1 confirmatory count.
Usage: python -I calibrate_plot.py <collapse_table.csv> <out.png> <out.json>
"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
src, out, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
import json
df = pd.read_csv(src); rng = np.random.default_rng(0)
LO, HI, THR = 1.8, 2.2, 0.60
band = df[(df.dx_norm >= LO) & (df.dx_norm <= HI)]
fams = [f for f in df.family.unique() if f != "fgsm"]
short = {f: f.replace("benign_", "").replace("gaussian_", "g. ").replace("_compression", "").replace("random_", "") for f in fams}
def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0: return np.nan
    r = pd.Series(np.r_[a, b]).rank().values
    return (r[:len(a)].sum() - len(a)*(len(a)+1)/2) / (len(a)*len(b))
fg = band[band.family == "fgsm"]; srcs = band.source_idx.unique()
res = {}
for f in fams:
    fb = band[band.family == f]; a0 = auc(fg.score, fb.score)
    boots = []
    for _ in range(1000):
        s = rng.choice(srcs, len(srcs)); c = pd.Series(s).value_counts()
        w1 = fg.source_idx.map(c).fillna(0).astype(int); w2 = fb.source_idx.map(c).fillna(0).astype(int)
        boots.append(auc(np.repeat(fg.score.values, w1), np.repeat(fb.score.values, w2)))
    pool = np.r_[fg.score.values, fb.score.values]; nul = []
    for _ in range(1000):
        p = rng.permutation(pool); nul.append(auc(p[:len(fg)], p[len(fg):]))
    res[f] = dict(auc=a0, lo=np.nanpercentile(boots, 2.5), hi=np.nanpercentile(boots, 97.5),
                  n=len(fb), null95=np.percentile(nul, 95), null5=np.percentile(nul, 5))
fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
# A: score distributions in band
a = ax[0, 0]; bins = np.linspace(0, 1, 26)
a.hist(fg.score, bins=bins, histtype="step", lw=2.5, color="k", density=True, label=f"FGSM (n={len(fg)})")
for f in fams:
    a.hist(band[band.family == f].score, bins=bins, histtype="step", lw=1.6, density=True, label=f"{short[f]} (n={res[f]['n']})")
a.set(title=f"A. Score do detector único, faixa ‖Δx‖ ∈ [{LO},{HI}]\nmlp_10 · z · seed 42 (célula de calibração)", xlabel="score (P[FGSM])", ylabel="densidade"); a.legend(fontsize=8)
# B: AUC with CI, null band, threshold
a = ax[0, 1]; y = np.arange(len(fams))
for i, f in enumerate(fams):
    r = res[f]; a.plot([r["lo"], r["hi"]], [i, i], color="C0", lw=3); a.plot(r["auc"], i, "o", color="C0", ms=8)
    a.plot([r["null5"], r["null95"]], [i-0.25, i-0.25], color="gray", lw=6, alpha=.4)
    a.text(r["hi"]+0.01, i, f"{r['auc']:.3f}", va="center", fontsize=9)
a.axvline(THR, color="crimson", ls="--", label=f"critério proposto ≤ {THR}"); a.axvline(0.5, color="gray", lw=.8)
a.set_yticks(y, [short[f] for f in fams]); a.set_xlim(0, 1.05)
a.set(title="B. AUC FGSM-vs-família (IC 95% bootstrap por fonte)\ncinza = nulo por permutação (5–95%)", xlabel="AUC  (≤ limiar → 'sem prêmio')"); a.legend(fontsize=8, loc="lower left")
# C: threshold sensitivity
a = ax[1, 0]; ts = np.linspace(0.5, 0.9, 81)
for f in fams:
    a.step(ts, [res[f]["auc"] <= t for t in ts], where="post", label=short[f], lw=2)
a.axvline(THR, color="crimson", ls="--")
a.set(title="C. Sensibilidade: a classificação muda perto do limiar?", xlabel="limiar de AUC", ylabel="'sem prêmio' (1) / 'prêmio' (0)"); a.set_yticks([0, 1]); a.legend(fontsize=8)
# D: what does an AUC look like
a = ax[1, 1]; xs = np.linspace(-4, 7, 400)
from math import erf, sqrt
for k, A in enumerate([0.55, 0.60, 0.70, 0.85]):
    import statistics; d = sqrt(2)*statistics.NormalDist().inv_cdf(A)
    a.plot(xs, np.exp(-xs**2/2)/sqrt(2*np.pi) + k*0.45, color="gray")
    a.plot(xs, np.exp(-(xs-d)**2/2)/sqrt(2*np.pi) + k*0.45, color="C3")
    a.text(4.2, k*0.45+0.15, f"AUC {A:.2f}  (d'={d:.2f})", fontsize=10)
a.set(title="D. Referência: quanto duas distribuições se sobrepõem a cada AUC", yticks=[]); a.set_xlim(-4, 7)
fig.tight_layout(); fig.savefig(out, dpi=130)
json.dump({"cell": {"layer": "mlp_10", "rep": "z", "seed": 42, "band": [LO, HI]}, "threshold_proposed": THR, "n_fgsm_in_band": int(len(fg)), "n_boot": 1000, "n_perm": 1000, "families": {f: {k: (float(v) if not isinstance(v, int) else v) for k, v in res[f].items()} for f in fams}}, open(out_json, "w"), indent=2)
for f in fams: print(short[f], {k: round(v, 3) if isinstance(v, float) else v for k, v in res[f].items()})

"""Summarise the design choices of Hindcast. Reads figdata/e0_variants.csv and figdata/e0_rows.csv, writes figdata/e0_variants.json."""
import json, os
import numpy as np, pandas as pd
from scipy.stats import weightedtau, wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(os.path.dirname(HERE), "figdata")
V = pd.read_csv(os.path.join(FD, "e0_variants.csv"))
G = pd.read_csv(os.path.join(FD, "e0_rows.csv"))
LRS = sorted(G.lr.unique())
BASE = "walk-forward, 70/30"


def per_target(cfg, prefix):
    out = {}
    v = V[V.cfg == cfg]
    for lr in LRS:
        col = f"{prefix}_{lr:g}"
        m = v.merge(G[G.lr == lr][["model", "target", "gt"]], on=["model", "target"])
        for t, g in m.groupby("target"):
            x, y = -g[col].values.astype(float), -g["gt"].values.astype(float)
            if np.ptp(x) > 0 and np.ptp(y) > 0: out[(t, lr)] = weightedtau(x.copy(), y.copy())[0]
    return pd.Series(out)


def regret(cfg, prefix):
    out = []
    v = V[V.cfg == cfg]
    for lr in LRS:
        m = v.merge(G[G.lr == lr][["model", "target", "gt"]], on=["model", "target"])
        for t, g in m.groupby("target"):
            out.append(g["gt"].values[np.argmin(g[f"{prefix}_{lr:g}"].values)] - g["gt"].min())
    return float(np.mean(out))


base = per_target(BASE, "exact")
drift_of = G.groupby("target").drift.first()
res = {}
print(f"{'configuration':34s} {'exact':>6s} {'line':>6s} {'drift1':>7s} {'regret':>7s}   vs {BASE} (p)")
for cfg in V.cfg.unique():
    t, l = per_target(cfg, "exact"), per_target(cfg, "bud")
    d1 = t[t.index.get_level_values(0).map(drift_of) == 1.0].mean()
    diff = (t - base).dropna()
    p = float(wilcoxon(diff).pvalue) if (diff != 0).any() else 1.0
    res[cfg] = dict(exact=float(t.mean()), line=float(l.mean()), drift1=float(d1), regret=regret(cfg, "exact"), diff=float(diff.mean()), p=p)
    print(f"{cfg:34s} {t.mean():6.3f} {l.mean():6.3f} {d1:7.3f} {res[cfg]['regret']:7.3f}   {diff.mean():+.3f} ({p:.2g})")
json.dump(res, open(os.path.join(FD, "e0_variants.json"), "w"), indent=1)

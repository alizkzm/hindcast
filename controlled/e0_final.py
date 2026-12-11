"""Final numbers of the controlled study. The design was chosen on targets 0-29; everything reported is on targets 30-59.
Reads figdata/e0b_rows.csv, e0b_variants.csv, e0_variants.csv, e0_rows.csv, e0_line.csv. Writes figdata/e0_final.json and e0_gain_points.csv."""
import json, os
import numpy as np, pandas as pd
from scipy.stats import weightedtau, wilcoxon, spearmanr
HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(os.path.dirname(HERE), "figdata")
MAIN_CFG = "walk-forward, 85/15"


def load(rows, variants):
    D = pd.read_csv(os.path.join(FD, rows)); V = pd.read_csv(os.path.join(FD, variants))
    for c in ("tp_dl", "tp_pl", "tp_ta"):
        g = D.groupby(["target", "lr"])[c]
        D[c + "_n"] = (D[c] - g.transform("min")) / (g.transform("max") - g.transform("min") + 1e-12)
    D["template"] = D.tp_dl_n + D.tp_pl_n + D.tp_ta_n
    D["rho2"] = D.rho.clip(lower=0) ** 2
    return D, V


def add_cfg(D, V, cfg, tag):
    """Attach the exact and linear scores of one configuration to the rows, as columns tag_exact and tag_line."""
    v = V[V.cfg == cfg]
    out = D[["model", "target", "lr"]].copy(); ex, li = [], []
    idx = v.set_index(["model", "target"])
    for m, t, lr in zip(D.model, D.target, D.lr):
        r = idx.loc[(m, t)]
        ex.append(r[f"exact_{lr:g}"]); li.append(r[f"bud_{lr:g}"])
    D[tag + "_exact"], D[tag + "_line"] = ex, li
    D[tag + "_free"] = [idx.loc[(m, t)]["free"] for m, t in zip(D.model, D.target)]


def taus(D, col, sign):
    out = {}
    for (t, lr), g in D.groupby(["target", "lr"]):
        x, y = sign * g[col].values.astype(float), -g["gt"].values.astype(float)
        if np.ptp(x) > 0 and np.ptp(y) > 0: out[(t, lr)] = weightedtau(x.copy(), y.copy())[0]
    return pd.Series(out)


def regret(D, col, sign):
    return float(np.mean([g["gt"].values[np.argmax(sign * g[col].values)] - g["gt"].min() for _, g in D.groupby(["target", "lr"])]))


def top_rate(D, col, sign):
    return float(np.mean([g["gt"].values[np.argmax(sign * g[col].values)] == g["gt"].min() for _, g in D.groupby(["target", "lr"])]))


SCORES = {"Parameters": ("n_params", 1), "LFC": ("lfc", 1), "LogME": ("logme", 1), "RegScore": ("regscore", 1), "TEMPLATE": ("template", 1),
          "Gradient norm": ("gnorm", 1), "Zero-shot": ("e1", -1), "Hindcast": ("m_exact", -1), "Linear": ("m_line", -1), "No budget": ("m_free", -1),
          "Rho2": ("rho2", 1), "WF 70/30": ("a_exact", -1), "Last 10": ("l_exact", -1), "Shuffled": ("s_exact", -1), "Shuffled last": ("sl_exact", -1)}


def report(D, V):
    add_cfg(D, V, MAIN_CFG, "m"); add_cfg(D, V, "walk-forward, 70/30", "a"); add_cfg(D, V, "all windows, last 10\\% scored", "l")
    add_cfg(D, V, "shuffled 70/30", "s"); add_cfg(D, V, "shuffled, last 10\\% scored", "sl")
    T = {n: taus(D, c, s) for n, (c, s) in SCORES.items()}
    drift = D.groupby("target").drift.first()
    res = {}
    for n, t in T.items():
        c, s = SCORES[n]
        res[n] = dict(all=float(t.mean()), lr={f"{k:g}": float(v) for k, v in t.groupby(level=1).mean().items()},
                      drift={str(k): float(v) for k, v in t.groupby(t.index.get_level_values(0).map(drift)).mean().items()}, regret=regret(D, c, s), top=top_rate(D, c, s))
    pairs = {}
    for n in T:
        if n == "Hindcast": continue
        d = (T["Hindcast"] - T[n]).dropna()
        pairs[n] = dict(diff=float(d.mean()), p=float(wilcoxon(d).pvalue))
    return res, pairs, T


dev, dV = load("e0_rows.csv", "e0_variants.csv")
tes, tV = load("e0b_rows.csv", "e0b_variants.csv")
R_dev, P_dev, _ = report(dev, dV)
R_tes, P_tes, T = report(tes, tV)

for name, R, P in (("DEVELOPMENT targets 0-29", R_dev, P_dev), ("FRESH targets 30-59", R_tes, P_tes)):
    print(f"\n===== {name} =====")
    print(f"{'score':16s} {'all':>6s} {'1e-4':>6s} {'3e-4':>6s} {'1e-3':>6s} {'d0':>6s} {'d.5':>6s} {'d1':>6s} {'regret':>7s} {'top1':>6s}   Hindcast minus this (p)")
    for n, r in R.items():
        d = "" if n == "Hindcast" else f"{P[n]['diff']:+.3f} ({P[n]['p']:.2g})"
        print(f"{n:16s} {r['all']:6.3f} " + " ".join(f"{v:6.3f}" for v in r["lr"].values()) + " " + " ".join(f"{v:6.3f}" for v in r["drift"].values()) + f" {r['regret']:7.3f} {r['top']:6.2f}   {d}")

tes["pred"] = 1 - tes.m_exact / tes.e1; tes["real"] = 1 - tes["gt"] / tes.test0
gain = {f"{lr:g}": dict(spearman=float(spearmanr(g.pred, g.real)[0]), pred=float(g.pred.mean()), real=float(g.real.mean()), zero_gt=float(spearmanr(g.e1, g["gt"])[0])) for lr, g in tes.groupby("lr")}
print("\npredicted vs real gain:", {k: (round(v["spearman"], 3), round(v["pred"], 3), round(v["real"], 3)) for k, v in gain.items()})
tes.sample(min(len(tes), 400), random_state=0).rename(columns={"pred": "pred_b"})[["model", "target", "lr", "pred_b", "real"]].to_csv(os.path.join(FD, "e0_gain_points.csv"), index=False)

G = tes[tes.lr == tes.lr.min()]
surv = G.assign(wf=G.agree / G.inself, sh=G.shuf / G.inself).groupby("drift")[["wf", "sh"]].median()
grad = {str(k): dict(wf=float(v.wf), sh=float(v.sh), agree=float(G[G.drift == k].agree.mean()), shuf=float(G[G.drift == k].shuf.mean()),
                     inself=float(G[G.drift == k].inself.mean()), drift_term=float(G[G.drift == k].drift_term.mean())) for k, v in surv.iterrows()}
print("gradients:", {k: (round(v["wf"], 2), round(v["sh"], 2), round(v["agree"], 1), round(v["shuf"], 1), round(v["drift_term"], 1)) for k, v in grad.items()})

L = pd.read_csv(os.path.join(FD, "e0_line.csv"))
L["pred_gain"] = (L.e0 - L.pred) / L.e0; L["true_gain"] = (L.e0 - L.exact) / L.e0
line = {str(f): dict(pred=float(g.pred_gain.mean()), true=float(g.true_gain.mean()), corr=float(g.pred_gain.corr(g.true_gain))) for f, g in L.groupby("frac")}

variants = json.load(open(os.path.join(FD, "e0_variants.json")))
json.dump(dict(n_targets=int(tes.target.nunique()), n_dev=int(dev.target.nunique()), n_models=int(tes.model.nunique()), test=R_tes, dev=R_dev, pairs=P_tes, pairs_dev=P_dev,
               gain=gain, grad=grad, line=line, variants=variants), open(os.path.join(FD, "e0_final.json"), "w"), indent=1)

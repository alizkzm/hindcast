"""Summarise the controlled study. Reads figdata/e0_rows.csv and e0_line.csv, writes figdata/e0_results.json."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import weightedtau, spearmanr, wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(os.path.dirname(HERE), "figdata")
tag = sys.argv[1] if len(sys.argv) > 1 else "e0"
D = pd.read_csv(os.path.join(FD, f"{tag}_rows.csv"))
pd.set_option("display.width", 220)

for c in ("tp_dl", "tp_pl", "tp_ta"):
    g = D.groupby(["target", "lr"])[c]
    D[c + "_n"] = (D[c] - g.transform("min")) / (g.transform("max") - g.transform("min") + 1e-12)
D["template"] = D.tp_dl_n + D.tp_pl_n + D.tp_ta_n
D["zero_shot"] = -D.e1
D["rho2"] = D.rho.clip(lower=0) ** 2

SCORES = {
    "Parameters": ("n_params", 1), "LFC": ("lfc", 1), "LogME": ("logme", 1), "RegScore": ("regscore", 1), "TEMPLATE": ("template", 1),
    "Gradient norm": ("gnorm", 1), "Zero-shot": ("zero_shot", 1), "Transferable share rho2": ("rho2", 1),
    "Hindcast L2": ("l2_free", -1), "Hindcast L1": ("l1_free", -1), "Hindcast L2, budget": ("l2_bud", -1),
    "Hindcast L1, budget": ("l1_bud", -1), "Hindcast exact step": ("exact_bud", -1),
    "SGD direction L1": ("sgd_l1", -1), "SGD direction L2": ("sgd_l2", -1), "Shuffled split L1": ("sh_l1", -1), "Shuffled split L2": ("sh_l2", -1),
    "No embargo L1": ("noemb_l1", -1), "No embargo L2": ("noemb_l2", -1), "In-sample L1": ("ins_l1", -1), "In-sample L2": ("ins_l2", -1),
}

def per_target(col, sign, sub=None):
    df = D if sub is None else sub
    out = {}
    for (t, lr), g in df.groupby(["target", "lr"]):
        x, y = sign * g[col].values.astype(float), -g["gt"].values.astype(float)
        if np.ptp(x) > 0 and np.ptp(y) > 0: out[(t, lr)] = weightedtau(x.copy(), y.copy())[0]
    return pd.Series(out)

T = {n: per_target(c, s) for n, (c, s) in SCORES.items()}
print(f"{D.target.nunique()} targets, {D.model.nunique()} models, lrs {sorted(D.lr.unique())}\n")
print(f"{'score':28s} {'all':>7s} " + " ".join(f"{'lr=' + format(l, '.0e'):>9s}" for l in sorted(D.lr.unique())) + "   " +
      " ".join(f"{'drift ' + str(x):>9s}" for x in sorted(D.drift.unique())))
drift_of = D.groupby("target").drift.first()
rows = {}
for n, t in T.items():
    lr_m = t.groupby(level=1).mean()
    dr_m = t.groupby(t.index.get_level_values(0).map(drift_of)).mean()
    rows[n] = dict(all=float(t.mean()), lr={f"{k:g}": float(v) for k, v in lr_m.items()}, drift={str(k): float(v) for k, v in dr_m.items()})
    print(f"{n:28s} {t.mean():7.3f} " + " ".join(f"{v:9.3f}" for v in lr_m.values) + "   " + " ".join(f"{v:9.3f}" for v in dr_m.values))

def vs(a, b):
    d = (T[a] - T[b]).dropna()
    return float(d.mean()), float(wilcoxon(d).pvalue)
print()
pairs = [("Hindcast L1", "Zero-shot"), ("Hindcast L2", "Zero-shot"), ("Hindcast L1, budget", "Zero-shot"), ("Hindcast L2, budget", "Zero-shot"), ("Hindcast exact step", "Zero-shot"),
         ("Hindcast L1", "TEMPLATE"), ("Hindcast L1", "Shuffled split L1"), ("Hindcast L1", "In-sample L1"), ("Hindcast L1", "SGD direction L1"), ("Hindcast L2", "SGD direction L2")]
res_pairs = {}
for a, b in pairs:
    m, p = vs(a, b); res_pairs[f"{a} vs {b}"] = dict(diff=m, p=p)
    print(f"{a:24s} vs {b:22s} {m:+.3f}  p={p:.2g}")

def select(col, sign):
    out = []
    for (t, lr), g in D.groupby(["target", "lr"]):
        i = np.argmax(sign * g[col].values); out.append(dict(pick=g["gt"].values[i], best=g["gt"].min(), mean=g["gt"].mean()))
    o = pd.DataFrame(out); return float(o.pick.mean()), float((o.pick - o.best).mean()), float(o["mean"].mean())
reg = {n: select(c, s) for n, (c, s) in SCORES.items()}
print("\nselected model: mean test MASE, regret to the best"); [print(f"{n:28s} {v[0]:6.3f} {v[1]:6.3f}") for n, v in reg.items()]

E = D.groupby(["target", "lr"]).apply(lambda g: pd.Series(dict(rho_zero_gt=spearmanr(g.e1, g["gt"])[0], rho_test0_gt=spearmanr(g.test0, g["gt"])[0],
     spread_e=g.e1.max() / g.e1.min(), spread_keep=(1 - g.rho2).max() / (1 - g.rho2).min(), mean_gain=float(((g.test0 - g["gt"]) / g.test0).mean()))), include_groups=False)
print("\nzero-shot versus final MASE, per target"); print(E.groupby(level=1).mean().round(3))

print("\ngradients (SGD geometry), mean over model x target")
G = D[D.lr == D.lr.min()]
print(G.groupby("drift")[["agree", "shuf", "inself", "drift_term"]].mean().round(3))
small = G.n_params <= G.n_params.median()
G2 = G.assign(rel_ins=(G.inself - G.agree) / G.inself.abs(), rel_shuf=(G.shuf - G.agree) / G.shuf.abs(), big=~small)
print(G2.groupby("drift")[["rel_ins", "rel_shuf"]].median().round(3))
print("median cos-like: rho walk-forward", G.rho.median().round(3), "| shuffled", G.sh_rho.median().round(3), "| in-sample", G.ins_rho.median().round(3))
print(G.assign(d_sh=G.sh_rho - G.rho, d_in=G.ins_rho - G.rho).groupby("drift")[["d_sh", "d_in"]].mean().round(3))

L = pd.read_csv(os.path.join(FD, f"{tag if os.path.exists(os.path.join(FD, tag + '_line.csv')) else 'e0'}_line.csv"))
L["pred_gain"] = (L.e0 - L.pred) / L.e0; L["true_gain"] = (L.e0 - L.exact) / L.e0
print("\nlinearization: relative gain at a fraction of s*"); print(L.groupby("frac")[["pred_gain", "true_gain"]].mean().round(3))
print("corr(pred, true) by frac:", {f: round(g.pred_gain.corr(g.true_gain), 3) for f, g in L.groupby("frac")})

P = D.assign(pred=1 - D.l1_free / D.e1, real=1 - D["gt"] / D.test0, pred_b=1 - D.exact_bud / D.e1)
print("\npredicted vs realized relative gain (Spearman over model x target)")
print(P.groupby("lr").apply(lambda g: pd.Series(dict(free=spearmanr(g.pred, g.real)[0], budget=spearmanr(g.pred_b, g.real)[0], real=g.real.mean(), pred=g.pred.mean(), pred_b=g.pred_b.mean())), include_groups=False).round(3))

MAIN = "Hindcast exact step"
main_pairs = {b: dict(zip(("diff", "p"), vs(MAIN, b))) for b in ("Zero-shot", "LogME", "RegScore", "LFC", "TEMPLATE", "Hindcast L2", "Parameters", "Hindcast L1, budget", "Hindcast L2, budget")}
split_pairs = {b: dict(zip(("diff", "p"), vs("Hindcast L2", b))) for b in ("Shuffled split L2", "No embargo L2", "In-sample L2", "SGD direction L2")}
gain = {f"{lr:g}": dict(spearman=float(spearmanr(g.pred_b, g.real)[0]), real=float(g.real.mean()), pred=float(g.pred_b.mean()),
                        zero_gt=float(E.xs(lr, level=1).rho_zero_gt.mean())) for lr, g in P.groupby("lr")}
surv = G.assign(wf=G.agree / G.inself, sh=G.shuf / G.inself).groupby("drift")[["wf", "sh"]].median()
grad = {str(k): dict(wf=float(v.wf), sh=float(v.sh), agree=float(G[G.drift == k].agree.mean()), shuf=float(G[G.drift == k].shuf.mean()),
                     inself=float(G[G.drift == k].inself.mean()), drift_term=float(G[G.drift == k].drift_term.mean())) for k, v in surv.iterrows()}
out = dict(n_targets=int(D.target.nunique()), n_models=int(D.model.nunique()), scores=rows, pairs=res_pairs, main_pairs=main_pairs, split_pairs=split_pairs,
           select={k: dict(mase=v[0], regret=v[1]) for k, v in reg.items()}, gain=gain, grad=grad,
           line={str(f): dict(pred=float(g.pred_gain.mean()), true=float(g.true_gain.mean()), corr=float(g.pred_gain.corr(g.true_gain))) for f, g in L.groupby("frac")})
P.sample(min(len(P), 400), random_state=0)[["model", "target", "lr", "pred_b", "real"]].to_csv(os.path.join(FD, f"{tag}_gain_points.csv"), index=False)
print("\nmain score against:", {k: (round(v["diff"], 3), float(f"{v['p']:.2g}")) for k, v in main_pairs.items()})
print("gain with the real step:", {k: (round(v["spearman"], 3), round(v["pred"], 3), round(v["real"], 3)) for k, v in gain.items()})
json.dump(out, open(os.path.join(FD, f"{tag}_results.json"), "w"), indent=1)

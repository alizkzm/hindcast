"""Benchmark A analysis: weighted Kendall tau, regret and tests, written as paper_numbers.json
and report.md (every table, with the number of cells behind each value)."""
import json, os

import numpy as np
from scipy.stats import weightedtau, wilcoxon

from .data import DISPLAY
from .utils import Store

PAPER = {
    "\\#Parameters": "params", "LFC": "lfc", "LogME": "logme", "RegScore": "regscore", "TEMPLATE": "template",
    "Zero-shot": "zero_shot", "Meta-learner": "meta_learner", "TimeTic": "timetic", "\\method": "hindcast",
}
ABLATION = {
    "\\method (real step, budget)": "hindcast", "Linear prediction, no extra pass": "linear",
    "No budget, $\\Ef(0)(1-\\rhoplus^2)$": "no_budget", "$\\rhoplus^2$ only, no zero-shot error": "rho2",
    "Walk-forward, 70/30": "walk_70_30", "All windows, last 10\\% scored": "all_last_10",
    "Shuffled, 70/30": "shuffled_70_30", "Shuffled, last 10\\% scored": "shuffled_last_10",
    "Plain gradient direction": "sgd_direction", "No gap": "no_gap", "In-sample": "in_sample",
}


def tau(score, gt):
    """Weighted Kendall tau between a 'higher is better' score and the negative error."""
    x, y = np.asarray(score, float), -np.asarray(gt, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(y[ok]) == 0: return np.nan
    if np.ptp(x[ok]) == 0: return 0.0
    return float(weightedtau(x[ok], y[ok])[0])


def load(out):
    gt = Store(f"{out}/gt.jsonl").records()
    sc = Store(f"{out}/scores.jsonl").records()
    mt = Store(f"{out}/meta.jsonl").records() if os.path.exists(f"{out}/meta.jsonl") else []
    return gt, sc, mt


def ground_truth(gt):
    g = {}
    for r in gt:
        if r["stage"] == "gt": g.setdefault((r["model"], r["dataset"], r["horizon"], r["recipe"]), []).append(r["mase"])
    return {k: float(np.mean(v)) for k, v in g.items()}


def scores(sc, mt, regime, recipe, base_recipe):
    """{(dataset, horizon): {method: {model: higher-is-better score}}}"""
    hc_stage, ft_stage = ("hc", "feat") if regime == "standard" else ("hcfew", "featfew")
    S = {}
    def put(ds, hz, meth, model, v):
        S.setdefault((ds, hz), {}).setdefault(meth, {})[model] = v
    for r in sc:
        c = (r["dataset"], r["horizon"])
        if r["stage"] == "par":
            put(*c, "params", r["model"], float(r["n_params"]))
        elif r["stage"] == hc_stage and "S" in r:
            put(*c, "hindcast", r["model"], -r["S"][recipe] if recipe in r["S"] else np.nan)
            put(*c, "hindcast_nobudget", r["model"], -r["S"]["none"])
            put(*c, "zero_shot", r["model"], -r["zero_shot"])
            put(*c, "linear", r["model"], -r["lin_l1"].get(recipe, np.nan))
            put(*c, "no_budget", r["model"], -r["lin_l2_free"])
            put(*c, "rho2", r["model"], r["rho2"])
            for vname, v in (r.get("variants") or {}).items():
                if v: put(*c, vname, r["model"], -v["S"])
        elif r["stage"] == ft_stage:
            for k in ("logme", "regscore", "lfc", "tp_dl", "tp_pl", "tp_ta"):
                put(*c, k, r["model"], r[k])
    for r in mt:
        if r["stage"] == "meta" and r["regime"] == regime and r.get("recipe", base_recipe) == recipe:
            put(r["dataset"], r["horizon"], "timetic", r["model"], -r["timetic"])
            put(r["dataset"], r["horizon"], "meta_learner", r["model"], -r["meta_learner"])
    for c, m in S.items():
        if all(k in m for k in ("tp_dl", "tp_pl", "tp_ta")):
            models = list(m["tp_dl"])
            tot = {mo: 0.0 for mo in models}
            for k in ("tp_dl", "tp_pl", "tp_ta"):
                v = np.array([m[k][mo] for mo in models]); v = (v - v.min()) / (np.ptp(v) + 1e-12)
                for mo, x in zip(models, v): tot[mo] += x
            m["template"] = tot
    return S


def cell_taus(S, G, recipe, methods):
    """{method: {(dataset, horizon): tau}} and the regret of the selected model."""
    T, REG = {}, {}
    for (ds, hz), m in S.items():
        for meth in methods:
            if meth not in m: continue
            models = [mo for mo in m[meth] if (mo, ds, hz, recipe) in G]
            if len(models) < 3: continue
            sc = np.array([m[meth][mo] for mo in models]); gt = np.array([G[(mo, ds, hz, recipe)] for mo in models])
            T.setdefault(meth, {})[(ds, hz)] = tau(sc, gt)
            if np.isfinite(sc).any():
                REG.setdefault(meth, {})[(ds, hz)] = float(gt[np.nanargmax(sc)] - gt.min())
    return T, REG


def _avg(d, hz=None, ds=None):
    v = [x for (a, b), x in d.items() if (hz is None or b == hz) and (ds is None or a == ds) and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def analyse(cfg, out):
    gt, sc, mt = load(out)
    published = cfg["gt"].get("source") == "published"
    if published:
        from . import published as PUB
        G = PUB.ground_truth(cfg["gt"]["recipes"][0])
        paper = {k: v for k, v in PAPER.items() if v not in ("timetic", "meta_learner")}
    else:
        G = ground_truth(gt)
        paper = PAPER
    recipes = cfg["gt"]["recipes"]; base = recipes[0]
    horizons = list(cfg["data"]["horizons"]); datasets = cfg["data"]["datasets"]
    methods = list(paper.values()) + ["hindcast_nobudget"] + list(ABLATION.values())
    res = {"A": {}}
    std_S = scores(sc, mt, "standard", base, base)
    few_S = scores(sc, mt, "fewshot", base, base)
    T, REG = cell_taus(std_S, G, base, methods)
    TF, _ = cell_taus(few_S, G, base, methods)
    A = res["A"]
    A["std"] = {lab: [_avg(T.get(m, {}), hz=h) for h in horizons] for lab, m in paper.items()}
    A["few"] = {lab: [_avg(TF.get(m, {}), hz=h) for h in horizons] for lab, m in paper.items()}
    mid = "medium" if "medium" in horizons else horizons[len(horizons) // 2]
    A["medium"] = {lab: [_avg(T.get(m, {}), hz=mid, ds=d) for d in datasets] for lab, m in paper.items()}
    A["regret"] = {lab: _avg(REG.get(m, {}), hz=mid) for lab, m in paper.items()}
    A["datasets"] = [DISPLAY.get(d, d) for d in datasets]
    pv = {}
    others = [m for m in paper.values() if m != "hindcast"]
    for TT, h, lab in [(T, h, h.capitalize()) for h in horizons] + [(T, None, "Average"), (TF, None, "Few")]:
        best = max(others, key=lambda m: _avg(TT.get(m, {}), hz=h))
        keys = [k for k in TT.get("hindcast", {}) if (h is None or k[1] == h) and k in TT.get(best, {})]
        a = np.array([TT["hindcast"][k] for k in keys]); b = np.array([TT[best][k] for k in keys])
        ok = np.isfinite(a) & np.isfinite(b)
        pv[lab] = float(wilcoxon(a[ok], b[ok]).pvalue) if ok.sum() >= 3 and np.any(a[ok] != b[ok]) else float("nan")
    A["pvalues"] = pv
    rec = {}
    for r in recipes:
        Sr = scores(sc, mt, "standard", r, base)
        Tr, _ = cell_taus(Sr, G, r, ["zero_shot", "template", "timetic", "hindcast_nobudget", "hindcast"])
        rec[r] = {m: _avg(Tr.get(m, {})) for m in ["zero_shot", "template", "timetic", "hindcast_nobudget", "hindcast"]}
    A["recipe"] = {"Zero-shot": [rec[r]["zero_shot"] for r in recipes], "TEMPLATE": [rec[r]["template"] for r in recipes],
                   "TimeTic": [rec[r]["timetic"] for r in recipes], "\\method, no budget": [rec[r]["hindcast_nobudget"] for r in recipes],
                   "\\method": [rec[r]["hindcast"] for r in recipes]}
    A["recipe_names"] = recipes
    A["ablation"] = {lab: _avg(T.get(m, {})) for lab, m in ABLATION.items()}
    A["ablation_cells"] = {lab: len(T.get(m, {})) for lab, m in ABLATION.items()}
    A["seconds"] = {"hindcast": float(np.mean([r["seconds"] for r in sc if r["stage"] == "hc" and "seconds" in r] or [np.nan])),
                    "finetune": float(np.mean([r["seconds"] for r in gt if r["stage"] == "gt" and r["recipe"] == base] or [np.nan]))}
    A["cells"] = {lab: len(T.get(m, {})) for lab, m in paper.items()}
    A["published_gt"] = published
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/paper_numbers.json", "w"), indent=1)
    _report(res, T, horizons, datasets, out, published)
    return res


def _report(res, T, horizons, datasets, out, published=False):
    A = res["A"]
    gt = "the published ground truth of TimeTic (Table C)" if published else "the test MASE after fine-tuning"
    L = ["# Benchmark A report", "", f"Weighted Kendall tau between each score and {gt} (higher is better).", ""]
    L += ["## Standard", "", "| Method | " + " | ".join(horizons) + " | Avg | cells |", "|---" * (len(horizons) + 3) + "|"]
    for lab, v in A["std"].items():
        L.append(f"| {lab} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {np.nanmean(v):.3f} | {A['cells'][lab]} |")
    L += ["", "## Few-shot", "", "| Method | " + " | ".join(horizons) + " |", "|---" * (len(horizons) + 1) + "|"]
    for lab, v in A["few"].items():
        L.append(f"| {lab} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
    L += ["", "## Medium horizon per dataset", "", "| Method | " + " | ".join(A["datasets"]) + " |", "|---" * (len(datasets) + 1) + "|"]
    for lab, v in A["medium"].items():
        L.append(f"| {lab} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
    L += ["", "## Regret (medium, base recipe, MASE)", ""] + [f"- {lab}: {v:.3f}" for lab, v in A["regret"].items()]
    L += ["", "## Recipes (" + ", ".join(A["recipe_names"]) + ")", ""] + [f"- {lab}: " + ", ".join(f"{x:.3f}" for x in v) for lab, v in A["recipe"].items()]
    L += ["", "## Ablation (average over cells)", ""] + [f"- {lab}: {v:.3f} ({A['ablation_cells'][lab]} cells)" for lab, v in A["ablation"].items()]
    L += ["", "## p-values (Wilcoxon, Hindcast vs best other)", ""] + [f"- {k}: {v:.4f}" for k, v in A["pvalues"].items()]
    L += ["", f"Mean seconds: Hindcast {A['seconds']['hindcast']:.1f}, fine-tuning {A['seconds']['finetune']:.1f}", ""]
    open(f"{out}/report.md", "w", encoding="utf-8").write("\n".join(L))

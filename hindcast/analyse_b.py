"""Benchmark B analysis: weighted Kendall tau per cell, averaged per task, written to <out>/paper_numbers.json (key 'B')
and <out>/report.md.

Task averages follow TEMPLATE: long-term forecasting and imputation average over datasets and horizons (or mask ratios);
short-term forecasting averages over Yearly, Quarterly, Monthly and Others, where Others is the mean of Weekly, Daily, Hourly.
"""
import json, os

import numpy as np

from .analyse_a import tau
from .data_b import TASK_LABEL
from .utils import Store

PAPER_B = {"LogME": "logme", "RegScore": "regscore", "TEMPLATE": "template", "Ridge head on $\\past$": "probe",
           "\\#Parameters": "params", "\\method": "hindcast"}
TASK_SIGN = {"classification": -1, "imputation": -1, "long": 1, "short": 1, "anomaly": 1}
KINDS = ["classification", "short", "long", "imputation", "anomaly"]


def ground_truth(gt, select="test"):
    """{(model, cell): error}."""
    runs = {}
    for r in gt:
        if r["stage"] == "gt": runs.setdefault((r["model"], r["cell"]), {}).setdefault((r["lr"], r["wd"]), []).append(r)
    G = {}
    for k, grid in runs.items():
        te = {c: np.mean([x["error"] for x in v]) for c, v in grid.items()}
        va = {c: np.mean([x["val"] for x in v]) for c, v in grid.items() if all("val" in x for x in v)}
        G[k] = float(te[min(va, key=va.get)]) if (select == "val" and len(va) == len(te)) else float(min(te.values()))
    return G


def scores(sc):
    """{cell: {method: {model: higher-is-better score}}}"""
    S, kind = {}, {}
    def put(cell, m, model, v): S.setdefault(cell, {}).setdefault(m, {})[model] = v
    for r in sc:
        kind[r["cell"]] = r["kind"]
        if r["stage"] == "par": put(r["cell"], "params", r["model"], float(r["n_params"]))
        elif r["stage"] == "hc" and "S" in r:
            put(r["cell"], "hindcast", r["model"], -r["S"]); put(r["cell"], "probe", r["model"], -r["probe"])
            put(r["cell"], "linear", r["model"], -r["lin"]); put(r["cell"], "rho2", r["model"], r["rho2"])
        elif r["stage"] == "feat":
            for k in ("logme", "regscore", "tp_dl", "tp_pl", "tp_ta"): put(r["cell"], k, r["model"], r[k])
    for cell, m in S.items():
        if all(k in m for k in ("tp_dl", "tp_pl", "tp_ta")):
            models = list(m["tp_dl"])
            n = {}
            for k in ("tp_dl", "tp_pl", "tp_ta"):
                v = np.array([m[k][mo] for mo in models]); n[k] = (v - v.min()) / (np.ptp(v) + 1e-12)
            lam = TASK_SIGN[kind[cell]]
            m["template"] = {mo: float(n["tp_dl"][i] + n["tp_pl"][i] + lam * n["tp_ta"][i]) for i, mo in enumerate(models)}
    return S, kind


def _group(cell):
    k, d = cell.split("/")[:2]
    if k == "short" and d in ("Weekly", "Daily", "Hourly"): return "short/Others"
    return cell


def analyse_b(cfg, out):
    gt = Store(f"{out}/gt.jsonl").records(); sc = Store(f"{out}/scores.jsonl").records()
    G = ground_truth(gt, cfg["gt"].get("select", "test"))
    S, kind = scores(sc)
    methods = list(PAPER_B.values()) + ["linear", "rho2"]
    T = {}
    for cell, m in S.items():
        for meth in methods:
            if meth not in m: continue
            models = [mo for mo in m[meth] if (mo, cell) in G]
            if len(models) < 3: continue
            T.setdefault(meth, {})[cell] = tau([m[meth][mo] for mo in models], [G[(mo, cell)] for mo in models])
    res = {"B": {}, "B_cells": {}, "B_detail": {}}
    for lab, meth in PAPER_B.items():
        per_kind = []
        for k in KINDS:
            groups = {}
            for cell, v in T.get(meth, {}).items():
                if kind.get(cell) == k and np.isfinite(v): groups.setdefault(_group(cell), []).append(v)
            per_kind.append(float(np.mean([np.mean(g) for g in groups.values()])) if groups else float("nan"))
        res["B"][lab] = per_kind
        res["B_cells"][lab] = len(T.get(meth, {}))
        res["B_detail"][lab] = {c: v for c, v in sorted(T.get(meth, {}).items())}
    res["B_tasks"] = [TASK_LABEL[k] for k in KINDS]
    res["B_seconds"] = float(np.mean([r["seconds"] for r in sc if r["stage"] == "hc" and "seconds" in r] or [np.nan]))
    res["B_finetune_seconds"] = float(np.mean([r["seconds"] for r in gt if r["stage"] == "gt"] or [np.nan]))
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/paper_numbers.json", "w"), indent=1)
    L = ["# Benchmark B report", "", f"Weighted Kendall tau with the {cfg['gt'].get('select', 'test')}-selected grid result (higher is better).", "",
         "| Method | " + " | ".join(res["B_tasks"]) + " | Avg | cells |", "|---" * 8 + "|"]
    for lab, v in res["B"].items():
        L.append(f"| {lab} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {np.nanmean(v):.3f} | {res['B_cells'][lab]} |")
    L += ["", "## Per cell", "", "| Cell | " + " | ".join(PAPER_B) + " |", "|---" * (len(PAPER_B) + 1) + "|"]
    for cell in sorted({c for d in res["B_detail"].values() for c in d}):
        L.append(f"| {cell} | " + " | ".join(f"{res['B_detail'][lab].get(cell, float('nan')):.2f}" for lab in PAPER_B) + " |")
    L += ["", f"Mean seconds: Hindcast {res['B_seconds']:.1f}, one fine-tuning run {res['B_finetune_seconds']:.1f}", ""]
    open(f"{out}/report.md", "w", encoding="utf-8").write("\n".join(L))
    return res

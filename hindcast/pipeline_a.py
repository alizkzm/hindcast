"""Benchmark A: ground truth, scores, and the scores that need past runs (TimeTic, meta-learner).

Stages (each resumable, results in <out>/*.jsonl):
  gt     fine-tune every model with every recipe and seed; also the zero-shot test errors      -> gt.jsonl
  score  Hindcast (standard and few-shot), feature baselines, entropy profiles, #parameters   -> scores.jsonl
  meta   TimeTic and the meta-learner, leave one dataset out (needs gt and score of all models) -> meta.jsonl
Stages gt and score need the model, so run them once per model in the model's environment (see envs/ and scripts/).
"""
import math, time

import numpy as np
import torch

from . import data as D
from .baselines import features as feat
from .baselines import meta, tsfeatures
from .finetune import run_recipe, steps_per_epoch, test_errors
from .method import hindcast
from .models import load_adapter
from .utils import Store, device, key_of, seed_all


def _log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _cells(cfg, args):
    ds = args.datasets or cfg["data"]["datasets"]
    hz = args.horizons or list(cfg["data"]["horizons"])
    return [(d, h) for d in ds for h in hz]


def budgets(cfg, task):
    """eta * T for each recipe (None for the grid, which has no single budget), plus the unbudgeted step."""
    out = {}
    n = len(task.train)
    if cfg["gt"].get("budget_windows") == "full":
        n = max(n, D.full_train_windows(task.name, task.C, task.H, cfg["data"].get("test_frac", 0.1)))
    for name in cfg["gt"]["recipes"]:
        r = cfg["recipes"][name]
        if "grid" in r:
            out[name] = None
        else:
            out[name] = r["lr"] * r.get("epochs", 1) * steps_per_epoch(n, r.get("batch_size", 32))
    out["none"] = None
    return out


# --------------------------------------------------------------------------------------------------------- gt
def _seeds(cfg, recipe):
    """Seeds of a recipe: gt.seeds for the first (base) recipe, gt.extra_seeds (default: the same) for the others."""
    g = cfg["gt"]
    return g["seeds"] if recipe == g["recipes"][0] else g.get("extra_seeds", g["seeds"])


def stage_gt(cfg, args):
    store = Store(f"{args.out}/gt.jsonl")
    dev = device()
    for model in args.models:
        adapter = None
        for ds, hz in _cells(cfg, args):
            task = D.tasks_for(cfg, ds, hz)
            if task is None:
                _log(f"skip {ds}/{hz}: series too short"); continue
            kz = key_of("zs", model, ds, hz)
            todo = [(r, s) for r in cfg["gt"]["recipes"] for s in _seeds(cfg, r) if not store.has(key_of("gt", model, ds, hz, r, s))]
            if store.has(kz) and not todo: continue
            if adapter is None:
                _log(f"load {model}"); adapter = load_adapter(model, dev); adapter.module.eval()
            if not store.has(kz):
                err = test_errors(adapter, task)
                store.add(dict(key=kz, stage="zs", model=model, dataset=ds, horizon=hz, mase=float(err.mean()), err=err.tolist(),
                               test=task.test.tolist(), meta=task.meta))
            for rname, seed in todo:
                _log(f"gt {model} {ds}/{hz} {rname} seed {seed}  ({len(task.train)} windows)")
                seed_all(seed)
                res = run_recipe(adapter, task, cfg["recipes"][rname], seed, cfg.get("finetune", {}), log=_log)
                store.add(dict(key=key_of("gt", model, ds, hz, rname, seed), stage="gt", model=model, dataset=ds, horizon=hz,
                               recipe=rname, seed=seed, **res))
        del adapter
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


# --------------------------------------------------------------------------------------------------------- score
def stage_score(cfg, args):
    store = Store(f"{args.out}/scores.jsonl")
    dev = device()
    sc = cfg.get("score", {})
    for model in args.models:
        adapter = None
        for ds, hz in _cells(cfg, args):
            task = D.tasks_for(cfg, ds, hz)
            if task is None: continue
            keys = {r: key_of(r, model, ds, hz) for r in ("hc", "hcfew", "feat", "featfew", "prof", "par")}
            if all(store.has(k) for k in keys.values()): continue
            if adapter is None:
                _log(f"load {model}"); adapter = load_adapter(model, dev); adapter.module.eval()
            base = dict(model=model, dataset=ds, horizon=hz)
            snap = adapter.snapshot()
            bud = budgets(cfg, task)
            if not store.has(keys["par"]):
                store.add(dict(key=keys["par"], stage="par", n_params=adapter.n_params(), **base))
            variants = sc.get("variants", False) and (ds in sc.get("variant_datasets", cfg["data"]["datasets"]))
            if not store.has(keys["hc"]):
                _log(f"hindcast {model} {ds}/{hz}")
                seed_all(0)
                store.add(dict(key=keys["hc"], stage="hc", **base, **hindcast(adapter, task, bud, cfg, 0, None, variants, snap)))
            if not store.has(keys["hcfew"]):
                _log(f"hindcast few-shot {model} {ds}/{hz}")
                store.add(dict(key=keys["hcfew"], stage="hcfew", **base,
                               **hindcast(adapter, task, bud, cfg, 0, cfg.get("fewshot", {}).get("windows", 100), False, snap)))
            nfeat = sc.get("feature_windows", 512)
            if not store.has(keys["feat"]):
                w = task.train[np.linspace(0, len(task.train) - 1, min(nfeat, len(task.train))).astype(int)]
                store.add(dict(key=keys["feat"], stage="feat", **base, **feat.feature_scores(adapter, task, w)))
            if not store.has(keys["featfew"]):
                w = task.train[np.linspace(0, len(task.train) - 1, min(cfg.get("fewshot", {}).get("windows", 100), len(task.train))).astype(int)]
                store.add(dict(key=keys["featfew"], stage="featfew", **base, **feat.feature_scores(adapter, task, w)))
            if not store.has(keys["prof"]):
                w = task.train[np.linspace(0, len(task.train) - 1, min(sc.get("profile_windows", 64), len(task.train))).astype(int)]
                store.add(dict(key=keys["prof"], stage="prof", **base, profile=meta.entropy_profile(adapter, task, w)))
            adapter.restore(snap)
        del adapter
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


# --------------------------------------------------------------------------------------------------------- meta
def _seed_mean(rows, field="err"):
    return np.mean([np.asarray(r[field]) for r in rows], axis=0)


def stage_meta(cfg, args):
    """TimeTic and the meta-learner for every model and cell, with leave-one-dataset-out context."""
    gt, sc = Store(f"{args.out}/gt.jsonl").records(), Store(f"{args.out}/scores.jsonl").records()
    store = Store(f"{args.out}/meta.jsonl")
    tt = cfg.get("timetic", {})
    base_recipe = cfg["gt"]["recipes"][0]
    for recipe in tt.get("recipes", [base_recipe]):
        if recipe in cfg["gt"]["recipes"]:
            _meta_one_recipe(cfg, args, gt, sc, store, tt, recipe, regimes=("standard", "fewshot") if recipe == base_recipe else ("standard",))


def _meta_one_recipe(cfg, args, gt, sc, store, tt, recipe, regimes):
    models = args.models
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    by = {}
    for r in gt:
        if r["stage"] == "gt" and r["recipe"] == recipe: by.setdefault((r["model"], r["dataset"], r["horizon"]), []).append(r)
    zs = {(r["model"], r["dataset"], r["horizon"]): r for r in gt if r["stage"] == "zs"}
    prof = {(r["model"], r["dataset"], r["horizon"]): r["profile"] for r in sc if r["stage"] == "prof"}
    hcr = {(r["stage"], r["model"], r["dataset"], r["horizon"]): r for r in sc if r["stage"] in ("hc", "hcfew")}
    feats_cache = {}

    def wfeat(ds, hz, windows):
        k = (ds, hz, len(windows), tuple(map(tuple, windows[:3])))
        if k not in feats_cache:
            task = D.tasks_for(cfg, ds, hz)
            feats_cache[k] = tsfeatures.features_of(task, np.asarray(windows, dtype=int))
        return feats_cache[k]

    for ds, hz in _cells(cfg, args):
        others = [d for d in cfg["data"]["datasets"] if d != ds]
        # ---- context rows from every model on the other datasets (TimeTic) ----
        rows = dict(data=[], profile=[], zs=[], y=[])
        rng = np.random.default_rng(0)
        for d2 in others:
            for m2 in models:
                if (m2, d2, hz) not in by or (m2, d2, hz) not in zs or (m2, d2, hz) not in prof: continue
                z = zs[(m2, d2, hz)]
                y = _seed_mean(by[(m2, d2, hz)])
                win = np.asarray(z["test"], dtype=int)
                take = np.sort(rng.choice(len(win), min(len(win), tt.get("rows_per_pair", 200)), replace=False))
                rows["data"].append(wfeat(d2, hz, win)[take]); rows["y"].append(y[take])
                rows["zs"].append(np.asarray(z["err"])[take]); rows["profile"].append(np.tile(prof[(m2, d2, hz)], (len(take), 1)))
        if not rows["y"]:
            _log(f"meta {ds}/{hz}: no context yet"); continue
        ctx_rows = {k: np.concatenate(v) for k, v in rows.items()}
        sel = None
        for model in models:
            for regime, stage in (("standard", "hc"), ("fewshot", "hcfew")):
                if regime not in regimes: continue
                key = key_of("meta", model, ds, hz, regime, recipe)
                done = store.get(key)
                if (done and sorted(done.get("context_models", [])) == sorted(models)) or (stage, model, ds, hz) not in hcr                         or (model, ds, hz) not in prof: continue
                h = hcr[(stage, model, ds, hz)]
                win = np.asarray(h["windows_future"], dtype=int)
                tgt = dict(data=wfeat(ds, hz, win), profile=np.tile(prof[(model, ds, hz)], (len(win), 1)), zs=np.asarray(h["zs_future_windows"]))
                _log(f"timetic {model} {ds}/{hz} {regime}  ({len(ctx_rows['y'])} context rows)")
                pred, sel = meta.timetic(ctx_rows, tgt, tt.get("max_context", 6000), tt.get("features", 20), tt.get("regressor", "tabpfn"), 0, dev, sel)
                Xm, ym = [], []
                for d2 in others:
                    if (model, d2, hz) not in by: continue
                    t2 = D.tasks_for(cfg, d2, hz)
                    w2 = t2.train[np.linspace(0, len(t2.train) - 1, min(200, len(t2.train))).astype(int)]
                    Xm.append(wfeat(d2, hz, w2).mean(0)); ym.append(float(np.mean([r["mase"] for r in by[(model, d2, hz)]])))
                t1 = D.tasks_for(cfg, ds, hz)
                w1 = t1.train[np.linspace(0, len(t1.train) - 1, min(200, len(t1.train))).astype(int)]
                ml = meta.meta_learner(Xm, ym, wfeat(ds, hz, w1).mean(0)) if len(ym) >= 2 else float("nan")
                store.add(dict(key=key, stage="meta", model=model, dataset=ds, horizon=hz, regime=regime, recipe=recipe, context_models=list(models), timetic=pred,
                               meta_learner=ml, selected=sel, regressor=tt.get("regressor", "tabpfn")))

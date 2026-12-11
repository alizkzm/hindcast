"""Hindcast (Section 3 of the paper).

1. Split the training windows in time into past P and future F, with a gap.
2. Take B mini-batch gradients of the fine-tuning loss on P at theta_0 (no update); form the Adam direction d = m / sqrt(v).
3. Residual r of the existing forecast on F, and the change u of the forecast along -d, by a central difference.
4. Step s_eta = min(eta T, s*), with s* the best step on the line (weighted median for MASE, a+/c for squared error).
5. Score: the real MASE on F after moving to theta_0 - s_eta d (the change is not kept). Lower is better.
Errors are divided by the MASE scale of each series, so r and u are in MASE units.
"""
import time

import numpy as np
import torch


# ----------------------------------------------------------------------------------------------- directions
def direction(adapter, task, P, batches=16, batch_size=32, seed=0):
    """Mean gradient m, mean squared gradient v, and the Adam direction m / sqrt(v), over B mini-batches of P."""
    rng = np.random.default_rng(seed)
    params = adapter.params()
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    h = adapter.train_horizon(task.H)
    adapter.module.train()
    for _ in range(batches):
        idx = rng.choice(len(P), min(batch_size, len(P)), replace=False)
        ctx, fut = task.batch(P[idx], H=h)
        adapter.module.zero_grad(set_to_none=True)
        adapter.loss(ctx.to(adapter.device), fut.to(adapter.device)).backward()
        with torch.no_grad():
            for mi, vi, p in zip(m, v, params):
                if p.grad is not None:
                    mi.add_(p.grad); vi.add_(p.grad * p.grad)
    adapter.module.zero_grad(set_to_none=True)
    adapter.module.eval()
    with torch.no_grad():
        for mi, vi in zip(m, v):
            mi.div_(batches); vi.div_(batches)
        adam = [mi / (vi.sqrt() + 1e-12) for mi, vi in zip(m, v)]
    return adam, m


def _maxabs(d):
    return max(float(x.abs().max()) for x in d if x.numel())


# ----------------------------------------------------------------------------------------------- the line
def ray(adapter, task, F, snap, d, eps=1e-4):
    """Residual r and update u on the windows F, both [n, H] in MASE units, and the zero-shot forecast."""
    ctx, y = task.batch(F)
    sc = task.scales(F)[:, None]
    adapter.restore(snap)
    f0 = adapter.forecast(ctx, task.H)
    e = eps / max(_maxabs(d), 1e-30)
    adapter.move(snap, d, e); fp = adapter.forecast(ctx, task.H)
    adapter.move(snap, d, -e); fm = adapter.forecast(ctx, task.H)
    adapter.restore(snap)
    r = ((y - f0) / sc).numpy().astype(np.float64)
    u = ((fp - fm) / (2 * e) / sc).numpy().astype(np.float64)
    return r, u, ctx, y, sc


def l1_step(r, u):
    """argmin over s >= 0 of mean |r - s u|: a weighted median of r_i / u_i with weights |u_i|."""
    r, u = r.ravel(), u.ravel()
    ok = np.abs(u) > 1e-12
    if not ok.any(): return 0.0
    t, w = r[ok] / u[ok], np.abs(u[ok])
    o = np.argsort(t)
    c = np.cumsum(w[o])
    return max(float(t[o][np.searchsorted(c, 0.5 * c[-1])]), 0.0)


def line(r, u):
    """Quantities of the linear view: zero-shot errors, a, c, rho, and the best steps in L1 and L2."""
    e2, e1 = float((r ** 2).mean()), float(np.abs(r).mean())
    a, c = float((r * u).mean()), float((u ** 2).mean()) + 1e-30
    return dict(e1=e1, e2=e2, a=a, c=c, rho=a / np.sqrt(e2 * c + 1e-30), s1=l1_step(r, u), s2=max(a / c, 0.0))


@torch.no_grad()
def real_error(adapter, snap, d, s, ctx, y, sc, H):
    adapter.move(snap, d, s)
    f = adapter.forecast(ctx, H)
    adapter.restore(snap)
    return float(((y - f).abs() / sc).mean())


# ----------------------------------------------------------------------------------------------- full score
def hindcast(adapter, task, budgets, cfg, seed=0, fewshot=None, variants=False, snap=None):
    """All Hindcast scores for one model and task."""
    t0 = time.time()
    snap = snap or adapter.snapshot()
    hc = cfg["hindcast"]
    P, F = task.split(hc.get("future_frac", 0.15), _gap(hc, task), hc.get("max_future_windows", 128), fewshot=fewshot, seed=seed)
    if len(P) == 0 or len(F) == 0:
        return dict(error="empty split", n_past=len(P), n_future=len(F))
    adam, sgd = direction(adapter, task, P, hc.get("batches", 16), hc.get("batch_size", 32), seed)
    r, u, ctx, y, sc = ray(adapter, task, F, snap, adam, hc.get("fd_eps", 1e-4))
    L = line(r, u)
    out = dict(n_past=len(P), n_future=len(F), zero_shot=L["e1"], **{k: L[k] for k in ("e2", "a", "c", "rho", "s1", "s2")},
               rho2=max(L["rho"], 0.0) ** 2, lin_l2_free=L["e2"] * (1 - max(L["rho"], 0.0) ** 2),
               lin_l1_free=float(np.abs(r - L["s1"] * u).mean()), S={}, lin_l1={}, lin_l2={}, step={})
    for name, b in budgets.items():
        s1 = L["s1"] if b is None else min(L["s1"], b)
        s2 = L["s2"] if b is None else min(L["s2"], b)
        out["step"][name] = s1
        out["lin_l1"][name] = float(np.abs(r - s1 * u).mean())
        out["lin_l2"][name] = L["e2"] - 2 * s2 * L["a"] + s2 * s2 * L["c"]
        out["S"][name] = real_error(adapter, snap, adam, s1, ctx, y, sc, task.H)
    if variants:
        out["variants"] = _variants(adapter, task, budgets, cfg, seed, snap, sgd, hc)
    out["seconds"] = time.time() - t0
    out["windows_future"] = F.tolist()
    out["zs_future_windows"] = np.abs(r).mean(-1).tolist()
    return out


def _gap(hc, task):
    g = hc.get("gap", "horizon")
    return task.H if g == "horizon" else int(g)


def _variants(adapter, task, budgets, cfg, seed, snap, sgd, hc):
    """Ablation rows: other splits and the plain gradient direction, all scored with the real step and the budget."""
    base = list(budgets)[0]
    b = budgets[base]
    res = {}

    def score(P, F, d=None):
        if len(P) == 0 or len(F) == 0: return None
        if d is None: d, _ = direction(adapter, task, P, hc.get("batches", 16), hc.get("batch_size", 32), seed)
        r, u, ctx, y, sc = ray(adapter, task, F, snap, d, hc.get("fd_eps", 1e-4))
        L = line(r, u)
        s = L["s1"] if b is None else min(L["s1"], b)
        return dict(S=real_error(adapter, snap, d, s, ctx, y, sc, task.H), lin=float(np.abs(r - s * u).mean()), rho=L["rho"])

    gap, mf, ff = _gap(hc, task), hc.get("max_future_windows", 128), hc.get("future_frac", 0.15)
    P, F = task.split(ff, gap, mf, seed=seed)
    res["sgd_direction"] = score(P, F, sgd)
    res["no_gap"] = score(*task.split(ff, 0, mf, seed=seed))
    res["in_sample"] = score(*task.split(ff, gap, mf, seed=seed, mode="insample"))
    res["walk_70_30"] = score(*task.split(0.30, gap, mf, seed=seed))
    res["shuffled_70_30"] = score(*task.split(0.30, gap, mf, seed=seed, mode="shuffled"))
    _, last = task.split(0.10, 0, mf, seed=seed)
    lastset = {tuple(w) for w in last}
    others = np.array([w for w in task.train if tuple(w) not in lastset], dtype=int).reshape(-1, 2)
    res["all_last_10"] = score(task.train, last)
    res["shuffled_last_10"] = score(others, last)
    return res

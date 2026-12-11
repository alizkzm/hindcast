"""Benchmark B: pre-trained encoders with a new head on five tasks (TEMPLATE's benchmark), Section 3 'New heads' of the paper.

One protocol for every backbone:
  input   each window is normalised by its own mean and standard deviation (observed points only for imputation), as in RevIN;
          classification normalises each channel of a sample
  tokens  the output of the last block of the backbone, [B, T, d] (Adapter.tokens)
  head    forecasting, imputation, anomaly: a linear map from the flattened tokens to the H (or L) outputs;
          classification: tokens averaged over time, concatenated over channels, then a linear map to the K logits
  loss    squared error in normalised units (masked points only for imputation), cross-entropy for classification

Ground truth: the head starts from a ridge fit on the training windows at theta_0, then all parameters are fine-tuned with AdamW
on a grid of learning rates and weight decays, with the schedule of TSLib and TEMPLATE's code (finetune). The best test error
over the grid is the ground truth (TEMPLATE reports the best result of the grid; set gt.select: val to choose on the validation
split where one exists).

Hindcast without a budget: the head is a ridge fit on P, the direction is the Adam direction of the task loss on P over all
parameters, and the step is the best step of the linear form on F (a+/c for squared error, a Newton step on the line for
cross-entropy). The score is the real loss on F at that step. Lower is better.
"""
import math, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from . import data_b as DB
from .baselines import features as feat
from .models import load_adapter
from .utils import Store, device, key_of, seed_all


def _log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ----------------------------------------------------------------------------------------------- the task model
class BModel:
    def __init__(self, adapter, task, micro=64):
        self.a, self.task, self.micro = adapter, task, micro
        self.dev = adapter.device
        self.cls = task.kind == "classification"
        with torch.no_grad():
            D = self._phi(self._to(task.batch("train", [0]))["z"]).shape[-1]
        k = task.K if self.cls else (task.H if task.forecast else task.L)
        self.head = nn.Linear(D, k).to(self.dev)

    # ---- inputs ----
    def _to(self, b):
        """Normalised inputs z, normalised targets t, loss weights w, and the statistics to go back to raw units."""
        x = torch.as_tensor(b["x"], dtype=torch.float32, device=self.dev)
        if self.cls:
            m, s = x.mean(-1, keepdim=True), x.std(-1, keepdim=True).clamp(min=1e-5)
            return dict(z=(x - m) / s, t=torch.as_tensor(b["y"], device=self.dev).long())
        y = torch.as_tensor(b["y"], dtype=torch.float32, device=self.dev)
        if "mask" in b:
            mk = torch.as_tensor(b["mask"], device=self.dev)
            obs = (~mk).float()
            m = (x * obs).sum(-1, keepdim=True) / obs.sum(-1, keepdim=True)
            s = (((x - m) * obs) ** 2).sum(-1, keepdim=True).div(obs.sum(-1, keepdim=True)).sqrt().clamp(min=1e-5)
            z = ((x - m) / s) * obs
            w = mk.float()
        else:
            m, s = x.mean(-1, keepdim=True), x.std(-1, keepdim=True).clamp(min=1e-5)
            z, w = (x - m) / s, torch.ones_like(y)
        return dict(z=z, t=(y - m) / s, w=w, m=m, s=s, y=y)

    def _phi(self, z):
        if self.cls:
            B, C, L = z.shape
            tok = self.a.tokens(z.reshape(B * C, L))
            return tok.mean(1).reshape(B, -1)
        return self.a.tokens(z).flatten(1)

    def phi(self, b):
        return self._phi(self._to(b)["z"])

    # ---- outputs, loss ----
    def out(self, b):
        """Outputs in loss units (normalised values or logits), with targets and weights."""
        d = self._to(b)
        return self.head(self._phi(d["z"])), d

    def loss_of(self, o, d, reduce=True):
        if self.cls:
            return Fn.cross_entropy(o, d["t"], reduction="mean" if reduce else "none")
        e = ((o - d["t"]) ** 2) * d["w"]
        return e.sum() / d["w"].sum().clamp(min=1) if reduce else e.sum(-1) / d["w"].sum(-1).clamp(min=1)

    def loss(self, b):
        o, d = self.out(b)
        return self.loss_of(o, d)

    @torch.no_grad()
    def outputs(self, split, idx):
        """Outputs, targets and weights for many windows, in micro-batches, on the CPU."""
        O, T, W = [], [], []
        for i in range(0, len(idx), self.micro):
            o, d = self.out(self.task.batch(split, idx[i:i + self.micro]))
            O.append(o.float().cpu()); T.append(d["t"].cpu())
            if not self.cls: W.append(d["w"].cpu())
        return torch.cat(O), torch.cat(T), (torch.cat(W) if W else None)

    @torch.no_grad()
    def raw(self, split, idx):
        """Predictions in the units of the data (denormalised), with the true values."""
        P, Y = [], []
        for i in range(0, len(idx), self.micro):
            o, d = self.out(self.task.batch(split, idx[i:i + self.micro]))
            if self.cls:
                P.append(o.argmax(-1).cpu()); Y.append(d["t"].cpu())
            else:
                P.append((o * d["s"] + d["m"]).cpu()); Y.append(d["y"].cpu())
        return torch.cat(P).numpy(), torch.cat(Y).numpy()

    def params(self):
        return self.a.params() + list(self.head.parameters())

    def train(self, on=True):
        self.a.module.train(on); self.head.train(on)


# ----------------------------------------------------------------------------------------------- ridge head
@torch.no_grad()
def features_of(bm, split, idx):
    return torch.cat([bm.phi(bm.task.batch(split, idx[i:i + bm.micro])).double().cpu() for i in range(0, len(idx), bm.micro)])


@torch.no_grad()
def targets_of(bm, split, idx):
    T, W = [], []
    for i in range(0, len(idx), bm.micro):
        d = bm._to(bm.task.batch(split, idx[i:i + bm.micro]))
        T.append(d["t"].cpu()); W.append(None if bm.cls else d["w"].cpu())
    return torch.cat(T), (None if bm.cls else torch.cat(W))


def ridge(X, Y, lambdas=np.logspace(-5, 2, 15)):
    """Ridge regression with an intercept; the penalty (relative to the mean eigenvalue) is chosen by generalised
    cross-validation."""
    X, Y = X.double(), Y.double()
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    n, D = Xc.shape
    dual = D >= n
    ev, Q = torch.linalg.eigh(Xc @ Xc.T if dual else Xc.T @ Xc)
    ev = ev.clamp(min=0)
    scale = ev.mean().clamp(min=1e-12)
    QY = Q.T @ Yc if dual else Q.T @ (Xc.T @ Yc)
    best = None
    for lam in lambdas * float(scale):
        if dual:
            fit = Q @ ((ev / (ev + lam))[:, None] * QY)
        else:
            fit = Xc @ (Q @ (QY / (ev + lam)[:, None]))
        dof = float((ev / (ev + lam)).sum())
        gcv = float(((Yc - fit) ** 2).mean()) / max(1 - dof / n, 1e-3) ** 2
        if best is None or gcv < best[0]: best = (gcv, lam)
    lam = best[1]
    W = Xc.T @ (Q @ (QY / (ev + lam)[:, None])) if dual else Q @ (QY / (ev + lam)[:, None])
    return W.float(), (my - mx @ W).float()


def fit_head(bm, split, idx):
    """Ridge head on the frozen tokens at theta_0."""
    X = features_of(bm, split, idx)
    T, Wt = targets_of(bm, split, idx)
    if bm.cls:
        Y = Fn.one_hot(T, bm.task.K).double()
        W, b = ridge(X, Y)
        z = X.float() @ W + b
        tau = min(np.logspace(-1, 2.5, 22), key=lambda t: float(Fn.cross_entropy(z * t, T)))
        W, b = W * tau, b * tau
    else:
        W, b = ridge(X, T.double())
    with torch.no_grad():
        bm.head.weight.copy_(W.T.to(bm.dev)); bm.head.bias.copy_(b.to(bm.dev))


# ----------------------------------------------------------------------------------------------- metrics
def _point_adjust(pred, gt):
    """Point adjustment of the anomaly detection literature: a true segment counts as found if any of its points is flagged."""
    pred = pred.copy()
    i, n = 0, len(gt)
    while i < n:
        if gt[i] == 1:
            j = i
            while j < n and gt[j] == 1: j += 1
            if pred[i:j].any(): pred[i:j] = 1
            i = j
        else:
            i += 1
    return pred


def _f1(pred, gt):
    tp = float(((pred == 1) & (gt == 1)).sum()); fp = float(((pred == 1) & (gt == 0)).sum()); fn = float(((pred == 0) & (gt == 1)).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-12)


def _energy(bm, split, idx):
    """Squared reconstruction error per point, in normalised units, [n, L]."""
    o, t, _ = bm.outputs(split, idx)
    return ((o - t) ** 2).numpy()


def evaluate(bm, split="test", cap=None):
    """Test error (lower is better) and the task metric."""
    task = bm.task
    bm.train(False)
    idx = DB._even(task.n(split), cap)
    if task.kind == "classification":
        p, y = bm.raw(split, idx)
        acc = float((p == y).mean()); return dict(error=1 - acc, accuracy=acc)
    if task.kind == "anomaly":
        L, n = task.L, task.meta["test_points"]
        e_tr = _energy(bm, "train", DB._even(task.n("train"), cap)).ravel()
        e = _energy(bm, "test", np.arange(task.n("test")))
        C = task.meta["channels"]
        w = task.win["test"]
        per = np.zeros((C, n))
        for (c, t), v in zip(w, e): per[c, t:t + L] = v
        score = per.mean(0)
        thr = np.percentile(np.concatenate([e_tr, score]), 100 - task.meta["ratio"])
        f1 = _f1(_point_adjust((score > thr).astype(int), task.meta["labels"]), task.meta["labels"])
        return dict(error=1 - f1, f1=f1)
    p, y = bm.raw(split, idx)
    if task.kind == "short":
        smape = float(np.mean(200 * np.abs(p - y) / (np.abs(p) + np.abs(y) + 1e-8)))
        return dict(error=smape, smape=smape)
    if task.kind == "imputation":
        mk = task.masks[split][idx]
        mse = float(((p - y) ** 2)[mk].mean()); return dict(error=mse, mse=mse)
    mse = float(((p - y) ** 2).mean()); mae = float(np.abs(p - y).mean())
    return dict(error=mse, mse=mse, mae=mae)


# ----------------------------------------------------------------------------------------------- fine-tuning (ground truth)
def finetune(bm, snap_backbone, head0, lr, wd, epochs, seed, bs=32, micro=None, amp=None, cap=None, clip=4.0, patience=3,
             lradj="type1"):
    """Fine-tune backbone and head from (theta_0, ridge head) and return the test error and metric."""
    bm.a.restore(snap_backbone)
    with torch.no_grad():
        bm.head.weight.copy_(head0[0]); bm.head.bias.copy_(head0[1])
    seed_all(seed)
    params = bm.params()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    rng = np.random.default_rng(seed)
    n = bm.task.n("train")
    micro = micro or bs
    ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (amp == "bf16" and bm.dev.type == "cuda") else None
    has_val = "val" in getattr(bm.task, "win", {}) and bm.task.n("val") > 0
    stop_split = "val" if has_val else "test"
    best_err, best_state, best_ep, bad, ep = float("inf"), None, -1, 0, -1
    t0 = time.time()
    for ep in range(epochs):
        if lradj == "type1":
            for g in opt.param_groups: g["lr"] = lr * 0.5 ** ep
        bm.train(True)
        order = rng.permutation(n)
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(idx), micro):
                part = idx[j:j + micro]
                if ctx:
                    with ctx(): l = bm.loss(bm.task.batch("train", part))
                else:
                    l = bm.loss(bm.task.batch("train", part))
                (l * len(part) / len(idx)).backward()
            if clip: torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
        e = evaluate(bm, stop_split, cap)["error"]
        if e < best_err:
            best_err, best_ep, bad = e, ep, 0
            best_state = [p.detach().to("cpu", copy=True) for p in params]
        else:
            bad += 1
            if patience and bad >= patience: break
    with torch.no_grad():
        for p, b in zip(params, best_state): p.copy_(b.to(p.device))
    res = evaluate(bm, "test", cap)
    res.update(seconds=time.time() - t0, epochs_run=ep + 1, best_epoch=best_ep + 1, stop_split=stop_split,
               steps=(ep + 1) * math.ceil(n / bs))
    if has_val: res["val"] = best_err
    bm.a.restore(snap_backbone)
    return res


# ----------------------------------------------------------------------------------------------- Hindcast without budget
def split_pf(task, ff=0.15, gap_frac=None, max_future=128, seed=0):
    """Walk-forward split of the training windows: F = windows scored in the last ff of their series, P = windows that
    end before that, with a gap of one window (gap_frac in units of the series length overrides it)."""
    rng = np.random.default_rng(seed)
    n = task.n("train")
    if task.kind == "classification":
        o = rng.permutation(n); k = max(1, int(round(ff * n)))
        F, P = np.sort(o[:k]), np.sort(o[k:])
    else:
        start, end = task.order("train")
        w = task.win["train"]
        lens = np.array([len(task.series["train"][s]) for s in w[:, 0]], dtype=float)
        gap = gap_frac if gap_frac is not None else (task.H if task.forecast else task.L) / lens
        cut = 1 - ff
        F = np.flatnonzero(start >= cut)
        P = np.flatnonzero(end <= cut - gap)
    if len(F) > max_future:
        F = F[DB._even(len(F), max_future)]
    return P, F


def _snap(ps):
    return [p.detach().clone() for p in ps]


@torch.no_grad()
def _set(ps, snap, d=None, s=0.0):
    for i, (p, p0) in enumerate(zip(ps, snap)):
        p.copy_(p0 if d is None else p0 - s * d[i])


def direction(bm, P, batches=16, bs=32, seed=0):
    rng = np.random.default_rng(seed)
    ps = bm.params()
    m = [torch.zeros_like(p) for p in ps]; v = [torch.zeros_like(p) for p in ps]
    bm.train(True)
    for _ in range(batches):
        idx = rng.choice(P, min(bs, len(P)), replace=False)
        for p in ps: p.grad = None
        bm.loss(bm.task.batch("train", idx)).backward()
        with torch.no_grad():
            for mi, vi, p in zip(m, v, ps):
                if p.grad is not None: mi.add_(p.grad); vi.add_(p.grad * p.grad)
    for p in ps: p.grad = None
    bm.train(False)
    with torch.no_grad():
        return [(mi / batches) / ((vi / batches).sqrt() + 1e-12) for mi, vi in zip(m, v)]


def _loss_np(bm, o, t, w):
    if bm.cls: return float(Fn.cross_entropy(o, t))
    return float((((o - t) ** 2) * w).sum() / w.sum().clamp(min=1))


def hindcast_b(bm, cfg, seed=0):
    t0 = time.time()
    hc = cfg["hindcast"]
    task = bm.task
    P, F = split_pf(task, hc.get("future_frac", 0.15), None, hc.get("max_future_windows", 128), seed)
    if len(P) < 2 or len(F) == 0:
        return dict(error="empty split", n_past=len(P), n_future=len(F))
    Pr = P[DB._even(len(P), hc.get("ridge_windows", 2048))]
    fit_head(bm, "train", Pr)
    ps = bm.params(); snap = _snap(ps)
    d = direction(bm, P, hc.get("batches", 16), hc.get("batch_size", 32), seed)
    eps = hc.get("fd_eps", 1e-4) / max(float(max(x.abs().max() for x in d if x.numel())), 1e-30)
    o0, t, w = bm.outputs("train", F)
    _set(ps, snap, d, eps); op, _, _ = bm.outputs("train", F)
    _set(ps, snap, d, -eps); om, _, _ = bm.outputs("train", F)
    _set(ps, snap)
    u = (op - om) / (2 * eps)
    if bm.cls:
        p = o0.softmax(-1)
        g = Fn.one_hot(t, task.K).float() - p
        a = float((g * u).sum(-1).mean())
        c = float(((u ** 2 * p).sum(-1) - (u * p).sum(-1) ** 2).mean()) + 1e-30
        e0 = _loss_np(bm, o0, t, None)
        gain = min(1.0, max(a, 0.0) ** 2 / (2 * c) / max(e0, 1e-30))
        rho = math.copysign(math.sqrt(gain), a)
    else:
        r = (t - o0) * w
        uw = u * w
        nw = float(w.sum())
        a, c = float((r * uw).sum()) / nw, float((uw ** 2).sum()) / nw + 1e-30
        e0 = float((r ** 2).sum()) / nw
        rho = a / math.sqrt(e0 * c + 1e-30)
    s = max(a, 0.0) / c
    _set(ps, snap, d, s)
    o1, _, _ = bm.outputs("train", F)
    S = _loss_np(bm, o1, t, w)
    _set(ps, snap)
    lin = e0 - 2 * s * a + s * s * c if not bm.cls else e0 * (1 - max(rho, 0.0) ** 2)
    return dict(S=S, probe=e0, lin=lin, rho=rho, rho2=max(rho, 0.0) ** 2, a=a, c=c, step=s, n_past=len(P), n_future=len(F),
                seconds=time.time() - t0)


# ----------------------------------------------------------------------------------------------- feature baselines
@torch.no_grad()
def feature_scores_b(bm, idx):
    """LogME, RegScore and the parts of TEMPLATE on frozen features of training windows (first and last block, mean-pooled)."""
    task, a = bm.task, bm.a
    if bm.cls:
        b = task.batch("train", idx)
        d = bm._to(b)
        B, C, L = d["z"].shape
        z = d["z"].reshape(B * C, L)
        first, last = a.features(z)
        _, last_t = a.features(feat.trend(z.cpu()).to(z.device))
        first, last, last_t = (x.reshape(B, C, -1).mean(1) for x in (first, last, last_t))
        y = Fn.one_hot(d["t"], task.K).float().cpu().numpy()
        X = features_of(bm, "train", idx)
        out = dict(logme=feat.logme(X, y, max_outputs=64), regscore=feat.regscore(X, y))
    else:
        d = bm._to(task.batch("train", idx))
        first, last = a.features(d["z"])
        _, last_t = a.features(feat.trend(d["z"].cpu()).to(d["z"].device))
        y = d["t"].cpu().numpy()
        out = dict(logme=feat.logme(last, y), regscore=feat.regscore(last, y))
    out.update(feat.template_parts(first, last, last_t))
    return out


# ----------------------------------------------------------------------------------------------- stages
def _grid(cfg):
    g = cfg["gt"]["grid"]
    return [(lr, wd) for lr in g["lr"] for wd in g["weight_decay"]]


def _cells(cfg, args):
    allc = [c[0] for c in DB.cells(cfg)]
    if not args.cells: return allc
    return [c for c in allc if any(c == p or c.startswith(p.rstrip("/") + "/") or c.split("/")[0] == p for p in args.cells)]


def stage_gt(cfg, args):
    store = Store(f"{args.out}/gt.jsonl")
    dev = device()
    gcfg = cfg["gt"]
    for model in args.models:
        adapter = None
        for cell in _cells(cfg, args):
            todo = [(lr, wd, s) for lr, wd in _grid(cfg) for s in gcfg.get("seeds", [0]) if not store.has(key_of("gtb", model, cell, lr, wd, s))]
            if not todo: continue
            task = DB.task_for(cfg, cell)
            if adapter is None:
                _log(f"load {model}"); adapter = load_adapter(model, dev); adapter.module.eval()
            snap = adapter.snapshot()
            bm = BModel(adapter, task, cfg.get("micro", 64))
            bm.train(False)
            idx = DB._even(task.n("train"), cfg["hindcast"].get("ridge_windows", 2048))
            fit_head(bm, "train", idx)
            head0 = (bm.head.weight.detach().clone(), bm.head.bias.detach().clone())
            ep = gcfg["epochs"][task.kind] if isinstance(gcfg["epochs"], dict) else gcfg["epochs"]
            for lr, wd, s in todo:
                _log(f"gt {model} {cell} lr={lr:g} wd={wd:g} seed {s}  ({task.n('train')} windows, {ep} epochs)")
                res = finetune(bm, snap, head0, lr, wd, ep, s, gcfg.get("batch_size", 32), gcfg.get("micro_batch"),
                               gcfg.get("amp"), cfg["data"].get("max_eval_windows"), gcfg.get("clip", 4.0),
                               gcfg.get("patience", 3), gcfg.get("lradj", "type1"))
                store.add(dict(key=key_of("gtb", model, cell, lr, wd, s), stage="gt", model=model, cell=cell, kind=task.kind,
                               lr=lr, wd=wd, seed=s, **res))
            adapter.restore(snap)
            del bm
        del adapter
        if torch.cuda.is_available(): torch.cuda.empty_cache()


def stage_score(cfg, args):
    store = Store(f"{args.out}/scores.jsonl")
    dev = device()
    for model in args.models:
        adapter = None
        for cell in _cells(cfg, args):
            keys = {k: key_of(k, model, cell) for k in ("hcb", "ftb", "parb")}
            if all(store.has(k) for k in keys.values()): continue
            task = DB.task_for(cfg, cell)
            if adapter is None:
                _log(f"load {model}"); adapter = load_adapter(model, dev); adapter.module.eval()
            base = dict(model=model, cell=cell, kind=task.kind)
            snap = adapter.snapshot()
            bm = BModel(adapter, task, cfg.get("micro", 64))
            if not store.has(keys["parb"]):
                store.add(dict(key=keys["parb"], stage="par", n_params=adapter.n_params(), **base))
            if not store.has(keys["hcb"]):
                _log(f"hindcast {model} {cell}")
                seed_all(0)
                store.add(dict(key=keys["hcb"], stage="hc", **base, **hindcast_b(bm, cfg, 0)))
                adapter.restore(snap)
            if not store.has(keys["ftb"]):
                _log(f"features {model} {cell}")
                idx = DB._even(task.n("train"), cfg.get("score", {}).get("feature_windows", 512))
                store.add(dict(key=keys["ftb"], stage="feat", **base, **feature_scores_b(bm, idx)))
            del bm
        del adapter
        if torch.cuda.is_available(): torch.cuda.empty_cache()

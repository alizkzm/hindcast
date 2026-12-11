"""Baselines that learn from past fine-tuning runs: TimeTic (Yao et al., 2025) and a linear meta-learner (AutoForecast-style).

TimeTic, as described in the paper (no official code was available when this was written):
  rows = time windows; columns = 20 data features (greedy TotalVariance selection) + a 6-point entropy profile of the model
         + the zero-shot error of the window; target = the error of the window after fine-tuning.
  context = rows from every model on the other datasets (leave one dataset out); a tabular foundation model (TabPFN) predicts
  the target rows; the score of a model is the mean prediction over its target windows (lower is better).
"""
import math

import numpy as np
import torch


# ----------------------------------------------------------------------------------------------- entropy profile
def knn_entropy(X, k=3, chunk=2048):
    """Kozachenko-Leonenko k-nearest-neighbour estimate of differential entropy (nats)."""
    X = X.float()
    N, d = X.shape
    if N <= k + 1: return float("nan")
    X = X + 1e-6 * X.std() * torch.randn_like(X)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xd = X.to(dev)
    logr = []
    for i in range(0, N, chunk):
        D = torch.cdist(Xd[i:i + chunk], Xd)
        D[torch.arange(len(D)), torch.arange(i, i + len(D))] = float("inf")
        logr.append(torch.log(D.topk(k, largest=False).values[:, -1] + 1e-12).cpu())
    logr = torch.cat(logr).double()
    log_vd = d / 2 * math.log(math.pi) - math.lgamma(d / 2 + 1)
    return float(torch.special.digamma(torch.tensor(float(N))) - torch.special.digamma(torch.tensor(float(k))) + log_vd + d * logr.mean())


def entropy_profile(adapter, task, windows, points=6, max_tokens=10000):
    """Entropy of the token embeddings after every block, resampled to `points` values (TimeTic, Eq. 2)."""
    ctx, _ = task.batch(windows)
    layers = adapter.layer_outputs(ctx, mode="tokens", max_tokens=max_tokens)
    h = np.array([knn_entropy(t) for t in layers])
    if len(h) == 1: return [float(h[0])] * points
    return np.interp(np.linspace(0, 1, points), np.linspace(0, 1, len(h)), h).tolist()


# ----------------------------------------------------------------------------------------------- feature selection
def total_variance(X, y, k=100, seed=0):
    """TimeTic Eq. 1: mean within-cluster variance of y, clusters from 2 PCA components of the standardised features."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    Z = PCA(n_components=min(2, Z.shape[1]), random_state=seed).fit_transform(Z) if Z.shape[1] > 1 else Z
    k = min(k, len(np.unique(Z, axis=0)))
    lab = KMeans(n_clusters=max(k, 1), n_init=1, random_state=seed).fit_predict(Z)
    return float(np.mean([y[lab == c].var() for c in np.unique(lab)]))


def select_features(X, y, max_features=20, tol=1e-3, seed=0):
    """Greedy forward selection minimising TotalVariance (TimeTic, Algorithm 1)."""
    chosen, cur = [], float("inf")
    while len(chosen) < max_features:
        best = None
        for j in range(X.shape[1]):
            if j in chosen: continue
            tv = total_variance(X[:, chosen + [j]], y, seed=seed)
            if best is None or tv < best[0]: best = (tv, j)
        if best is None or cur - best[0] < tol: break
        cur = best[0]; chosen.append(best[1])
    return chosen


# ----------------------------------------------------------------------------------------------- predictors
def _regressor(kind, device):
    if kind == "tabpfn":
        import os
        from tabpfn import TabPFNRegressor
        kw = {"model_path": os.environ["TABPFN_MODEL_PATH"]} if os.environ.get("TABPFN_MODEL_PATH") else {}
        return TabPFNRegressor(device=device, **kw)
    if kind == "fallback":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=200, min_samples_leaf=5)
    raise ValueError(kind)


def timetic(ctx_rows, target_rows, max_context=6000, n_features=20, regressor="tabpfn", seed=0, device="cpu", sel=None):
    """ctx_rows / target_rows: dicts with 'data' [n, F], 'profile' [n, 6], 'zs' [n], and 'y' [n] for the context."""
    rng = np.random.default_rng(seed)
    n = len(ctx_rows["y"])
    keep = np.sort(rng.choice(n, min(n, max_context), replace=False))
    D, y = ctx_rows["data"][keep], ctx_rows["y"][keep]
    if sel is None:
        sel = select_features(D, y, n_features, seed=seed)
    def table(r, idx=None):
        idx = slice(None) if idx is None else idx
        return np.column_stack([r["data"][idx][:, sel], r["profile"][idx], r["zs"][idx]])
    reg = _regressor(regressor, device)
    reg.fit(table(ctx_rows, keep), y)
    return float(np.mean(reg.predict(table(target_rows)))), sel


def meta_learner(train_meta, train_y, target_meta, ridge=1.0):
    """AutoForecast-style linear model from dataset meta-features to fine-tuned error, for one model (lower is better)."""
    X = np.asarray(train_meta); y = np.asarray(train_y)
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    W = np.linalg.solve(Z1.T @ Z1 + ridge * np.eye(Z1.shape[1]), Z1.T @ y)
    z = (np.asarray(target_meta) - mu) / sd
    return float(np.r_[1.0, z] @ W)

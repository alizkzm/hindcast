"""Feature-based baselines computed on frozen features: LogME, RegScore, LFC, and the three parts of TEMPLATE.

Features are the mean-pooled outputs of the last block (first block too, for TEMPLATE) on the contexts of training windows.
Targets are the horizons, normalised by the mean and standard deviation of their own context, as models see them.
All scores are 'larger is better' except where noted; TEMPLATE's min-max normalisation across the pool and its task sign
are applied at analysis time, since they depend on the whole pool.
"""
import numpy as np
import torch
import torch.nn.functional as Fn


def _np(x):
    return x.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)


def logme(feat, y, max_outputs=16):
    """LogME (You et al., 2021): mean over output dimensions of the per-sample log evidence of Bayesian linear regression."""
    f, y = _np(feat), _np(y)
    f = f - f.mean(0)
    N, D = f.shape
    U, s, _ = np.linalg.svd(f, full_matrices=False)
    sig = s ** 2
    cols = np.linspace(0, y.shape[1] - 1, min(max_outputs, y.shape[1])).astype(int)
    ev = []
    for k in cols:
        t = y[:, k] - y[:, k].mean()
        z = U.T @ t
        a, b = 1.0, 1.0
        for _ in range(11):
            g = (b * sig / (a + b * sig)).sum()
            m2 = (b ** 2 * sig * z ** 2 / (a + b * sig) ** 2).sum()
            res = (t ** 2).sum() - (z ** 2).sum() + ((a * z / (a + b * sig)) ** 2).sum()
            a, b = g / (m2 + 1e-12), (N - g) / (res + 1e-12)
        ev.append((D / 2 * np.log(a) + N / 2 * np.log(b) - N / 2 * np.log(2 * np.pi) - b / 2 * res - a / 2 * m2
                   - 0.5 * np.log(a + b * sig).sum()) / N)
    return float(np.mean(ev))


def regscore(feat, y, ridge=1e-2):
    """RegScore (Nguyen et al., 2023): negative mean squared error of a ridge regression from features to targets."""
    f, y = _np(feat), _np(y)
    f, y = f - f.mean(0), y - y.mean(0)
    W = np.linalg.solve(f.T @ f + ridge * len(f) * np.eye(f.shape[1]), f.T @ y)
    return -float(((f @ W - y) ** 2).mean())


def _center(K):
    return K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()


def lfc(feat, y):
    """LFC (Deshpande et al., 2021): correlation between the centred feature kernel and the centred label kernel."""
    f, y = _np(feat), _np(y)
    Kf, Ky = _center(f @ f.T), _center(y @ y.T)
    return float((Kf * Ky).sum() / (np.linalg.norm(Kf) * np.linalg.norm(Ky) + 1e-12))


def _rbf(X):
    d = ((X[:, None] - X[None]) ** 2).sum(-1)
    med = np.median(d[d > 0]) if (d > 0).any() else 1.0
    return np.exp(-d / (2 * med + 1e-12))


def _gram(X):
    """The smaller Gram matrix, X^T X or X X^T, as in TEMPLATE's code."""
    return X.T @ X if X.shape[0] > X.shape[1] else X @ X.T


def _power_iteration(A, iters=10, seed=0):
    x = np.random.default_rng(seed).random(len(A))
    for _ in range(iters):
        x = A @ x
        x = x / (np.linalg.norm(x) + 1e-12)
    return x


def template_parts(first, last, last_trend):
    """TEMPLATE (Zhang et al., 2025), as in the official code (metric/metrics.py of iLearn-Lab/NeurIPS25-TEMPLATE),
    before the normalisation across models and the task sign: S_dl: Pearson correlation between the leading
    eigenvectors (power iteration) of the Gram matrices of the features of X and"""
    H, T, H1 = _np(last), _np(last_trend), _np(first)
    a, b = _power_iteration(_gram(H)), _power_iteration(_gram(T))
    dl = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    s = np.sqrt(np.maximum(np.linalg.eigvalsh(_gram(H)), 0))
    pl = float(s.max() / s.sum()) if s.sum() > 0 else 0.0
    K, L = _center(_rbf(H1)), _center(_rbf(H))
    ta = float((K * L).sum() / (np.linalg.norm(K) * np.linalg.norm(L) + 1e-12))
    return dict(tp_dl=dl, tp_pl=pl, tp_ta=ta)


def trend(ctx, k=25):
    """Moving average with replicated edges, as in the series decomposition used by TEMPLATE."""
    x = ctx[:, None].float()
    pad = (k - 1) // 2
    x = torch.cat([x[..., :1].expand(-1, -1, pad), x, x[..., -1:].expand(-1, -1, k - 1 - pad)], -1)
    return Fn.avg_pool1d(x, k, 1)[:, 0]


def feature_scores(adapter, task, windows):
    """All feature baselines on the given training windows."""
    ctx, fut = task.batch(windows)
    m, s = ctx.mean(-1, keepdim=True), ctx.std(-1, keepdim=True).clamp(min=1e-6)
    y = ((fut - m) / s).numpy()
    first, last = adapter.features(ctx)
    _, last_t = adapter.features(trend(ctx))
    out = dict(logme=logme(last, y), regscore=regscore(last, y), lfc=lfc(last, y))
    out.update(template_parts(first, last, last_t))
    return out

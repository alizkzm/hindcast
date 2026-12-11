"""A bank of 32 time series features per window, in the spirit of tsfeatures/tsfresh, used by TimeTic and the meta-learner.

TimeTic extracts more than 700 features with tsfresh and tsfeatures and keeps 20 by greedy TotalVariance selection. We use a
built-in bank with the most common of those features so that no extra package is needed, followed by the same selection
(selection is in meta.py). If tsfresh is installed, set timetic.tsfresh: true in the config to add its efficient feature set.
"""
import numpy as np

NAMES = ["mean", "std", "cv", "skew", "kurt", "min", "max", "q05", "q25", "q50", "q75", "q95", "iqr",
         "acf1", "acf2", "acf5", "acf10", "acf_season", "pacf1", "diff_std", "diff_acf1", "trend_r2", "trend_slope",
         "spectral_entropy", "peak_freq", "crossing_rate", "flat_spots", "longest_above_mean", "lumpiness",
         "stability", "max_level_shift", "max_var_shift"]


def _acf(x, lag):
    if lag >= len(x) - 1: return 0.0
    x = x - x.mean()
    d = (x * x).sum()
    return float((x[:-lag] * x[lag:]).sum() / d) if d > 0 else 0.0


def window_features(x, season=1):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    mu, sd = x.mean(), x.std() + 1e-12
    z = (x - mu) / sd
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    dx = np.diff(x)
    t = np.arange(n)
    slope, icpt = np.polyfit(t, x, 1)
    fit = slope * t + icpt
    r2 = 1 - ((x - fit) ** 2).sum() / (((x - mu) ** 2).sum() + 1e-12)
    p = np.abs(np.fft.rfft(z)) ** 2
    p = p[1:] / (p[1:].sum() + 1e-12)
    sent = float(-(p * np.log(p + 1e-12)).sum() / np.log(max(len(p), 2)))
    acf1, acf2 = _acf(x, 1), _acf(x, 2)
    pacf1 = acf1
    above = z > 0
    runs, cur = 0, 0
    for a in above:
        cur = cur + 1 if a else 0
        runs = max(runs, cur)
    bins = np.digitize(z, np.quantile(z, np.linspace(0, 1, 11)[1:-1]))
    flat, cur = 0, 1
    for i in range(1, n):
        cur = cur + 1 if bins[i] == bins[i - 1] else 1
        flat = max(flat, cur)
    w = max(n // 10, 2)
    chunks = [x[i:i + w] for i in range(0, n - w + 1, w)]
    means = np.array([c.mean() for c in chunks]); varis = np.array([c.var() for c in chunks])
    f = [mu, sd, sd / (abs(mu) + 1e-12), float((z ** 3).mean()), float((z ** 4).mean() - 3), x.min(), x.max(), *q, q[3] - q[1],
         acf1, acf2, _acf(x, 5), _acf(x, 10), _acf(x, season) if season > 1 else acf1, pacf1, dx.std(), _acf(dx, 1) if len(dx) > 2 else 0.0,
         r2, slope / sd, sent, float(np.argmax(p) + 1) / max(len(p), 1), float((np.diff(np.sign(z)) != 0).mean()),
         flat / n, runs / n, float(varis.var() / (sd ** 4 + 1e-12)), float(means.var() / (sd ** 2 + 1e-12)),
         float(np.abs(np.diff(means)).max() / sd) if len(means) > 1 else 0.0, float(np.abs(np.diff(varis)).max() / sd ** 2) if len(varis) > 1 else 0.0]
    return np.nan_to_num(np.array(f, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def features_of(task, windows):
    ctx, _ = task.batch(windows)
    return np.stack([window_features(c.numpy(), task.meta.get("season", 1)) for c in ctx])

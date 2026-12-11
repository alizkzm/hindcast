"""Benchmark B data: the five tasks and the datasets of TEMPLATE (Zhang et al., 2025, Table 8), read from the dataset folder of
the Time-Series-Library (TSLib, github.com/thuml/Time-Series-Library) and the UEA archive.

  long            ETTh1, ETTh2, ETTm1, ETTm2, electricity, traffic, weather; input 96; horizons 96/192/336/720; MSE
  short           M4 Yearly, Quarterly, Monthly, Weekly, Daily, Hourly; input 2H; SMAPE
  imputation      the seven long-term datasets; windows of 96 with 12.5/25/37.5/50% of the points masked; MSE on masked points
  anomaly         SMD, MSL, SMAP, SWaT, PSM; windows of 100, reconstruction; F1 with point adjustment
  classification  nine UEA datasets; accuracy

Multivariate series are used channel by channel: one training window is one channel of one time window, as in MOMENT and
PatchTST. For classification, the channels of a sample are encoded one by one and their pooled tokens are concatenated.
Splits, borders and scaling follow TSLib. Errors are 'lower is better': MSE, SMAPE, 1 - F1, 1 - accuracy.
"""
import os
from dataclasses import dataclass, field

import numpy as np

M4_H = {"Yearly": 6, "Quarterly": 8, "Monthly": 18, "Weekly": 13, "Daily": 14, "Hourly": 48}
LONG_PATHS = {"ETTh1": "ETT-small/ETTh1.csv", "ETTh2": "ETT-small/ETTh2.csv", "ETTm1": "ETT-small/ETTm1.csv",
              "ETTm2": "ETT-small/ETTm2.csv", "electricity": "electricity/electricity.csv", "traffic": "traffic/traffic.csv",
              "weather": "weather/weather.csv"}
ANOMALY_RATIO = {"SMD": 0.5, "MSL": 1.0, "SMAP": 1.0, "SWaT": 1.0, "PSM": 1.0}
TASK_LABEL = {"classification": "Classif.", "short": "Short", "long": "Long", "imputation": "Imput.", "anomaly": "Anomaly"}


# ----------------------------------------------------------------------------------------------- task containers
@dataclass
class WTask:
    """A windowed task (long, short, imputation, anomaly)."""
    name: str
    kind: str
    L: int
    H: int
    series: dict
    win: dict
    masks: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def forecast(self): return self.kind in ("long", "short")

    def n(self, split): return len(self.win[split])

    def batch(self, split, idx):
        w = self.win[split][np.asarray(idx, dtype=int)]
        S = self.series[split]
        x = np.stack([S[s][t:t + self.L] for s, t in w]).astype(np.float32)
        y = np.stack([S[s][t + self.L:t + self.L + self.H] for s, t in w]).astype(np.float32) if self.forecast else x.copy()
        b = dict(x=x, y=y)
        if self.kind == "imputation":
            b["mask"] = self.masks[split][np.asarray(idx, dtype=int)]
        return b

    def order(self, split="train"):
        """Position in time of the scored part of each window, as a fraction of its series' length (for the walk-forward split)."""
        w = self.win[split]
        lens = np.array([len(self.series[split][s]) for s in w[:, 0]], dtype=float)
        start = w[:, 1] + (self.L if self.forecast else 0)
        end = start + (self.H if self.forecast else self.L)
        return start / lens, end / lens


@dataclass
class CTask:
    """A classification task: x [N, C, L], integer labels y [N]."""
    name: str
    kind: str
    x: dict
    y: dict
    K: int
    meta: dict = field(default_factory=dict)
    L: int = 0
    H: int = 0

    def n(self, split): return len(self.y[split])

    def batch(self, split, idx):
        idx = np.asarray(idx, dtype=int)
        return dict(x=self.x[split][idx], y=self.y[split][idx])


# ----------------------------------------------------------------------------------------------- helpers
def _even(total, cap):
    return np.arange(total) if cap is None or total <= cap else np.linspace(0, total - 1, cap).astype(int)


def _windows(series, L, H, stride=1, cap=None):
    """Every (series, start) with a full window, then an even subsample of at most `cap` (spread over series and time)."""
    pairs = [(s, t) for s, x in enumerate(series) for t in range(0, len(x) - L - H + 1, stride)]
    pairs = np.array(pairs, dtype=int).reshape(-1, 2)
    return pairs[_even(len(pairs), cap)]


def _read_csv(path):
    import pandas as pd
    df = pd.read_csv(path)
    num = df.select_dtypes(include=[np.number])
    return num.to_numpy(np.float32)


def _standardise(train, *others):
    mu, sd = np.nanmean(train, 0), np.nanstd(train, 0) + 1e-8
    return [(a - mu) / sd for a in (train,) + others]


def _fill(a):
    """Replace NaN by linear interpolation along time (column-wise), edges by the nearest value."""
    a = np.array(a, dtype=np.float32)
    if a.ndim == 1: a = a[:, None]
    for c in range(a.shape[1]):
        v = a[:, c]; bad = ~np.isfinite(v)
        if bad.all(): a[:, c] = 0.0
        elif bad.any(): a[bad, c] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), v[~bad])
    return a


def _borders(name, n, L):
    """TSLib borders of train, validation and test (Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom)."""
    if name.startswith("ETTh") or name.startswith("ETTm"):
        k = 4 if name.startswith("ETTm") else 1
        a, b, c = 12 * 30 * 24 * k, 4 * 30 * 24 * k, 4 * 30 * 24 * k
        return (0, a), (a - L, a + b), (a + b - L, a + b + c)
    a, c = int(n * 0.7), int(n * 0.2)
    b = n - a - c
    return (0, a), (a - L, a + b), (n - c - L, n)


# ----------------------------------------------------------------------------------------------- loaders
def load_long(root, name, L, H, caps, kind="long", ratio=None, seed=0):
    A = _fill(_read_csv(os.path.join(root, LONG_PATHS[name])))
    (a0, a1), (v0, v1), (t0, t1) = _borders(name, len(A), L)
    tr, va, te = _standardise(A[a0:a1], A[v0:v1], A[t0:t1])
    series = {s: [x[:, c].copy() for c in range(x.shape[1])] for s, x in (("train", tr), ("val", va), ("test", te))}
    h = H if kind == "long" else 0
    win = {s: _windows(series[s], L, h, 1, caps.get(s)) for s in series}
    task = WTask(name=name, kind=kind, L=L, H=h, series=series, win=win, meta=dict(channels=A.shape[1], length=len(A)))
    if kind == "imputation":
        for s in series:
            rng = np.random.default_rng([seed, {"train": 0, "val": 1, "test": 2}[s], int(ratio * 1000)])
            m = rng.random((len(win[s]), L)) < ratio
            m[np.arange(len(m)), rng.integers(0, L, len(m))] = False
            task.masks[s] = m
        task.meta["ratio"] = ratio
    return task


def load_m4(root, freq, caps):
    """M4 from the csv files of the competition (TSLib's m4 folder): <Freq>-train.csv, <Freq>-test.csv."""
    import pandas as pd
    H = M4_H[freq]; L = 2 * H
    tr = pd.read_csv(os.path.join(root, "m4", f"{freq}-train.csv"), index_col=0)
    te = pd.read_csv(os.path.join(root, "m4", f"{freq}-test.csv"), index_col=0)
    trs = [r[np.isfinite(r)].astype(np.float32) for r in tr.to_numpy(np.float64)]
    tes = [r[np.isfinite(r)].astype(np.float32)[:H] for r in te.to_numpy(np.float64)]
    keep = _even(len(trs), caps.get("series"))
    trs, tes = [trs[i] for i in keep], [tes[i] for i in keep]
    test_series = []
    for a, b in zip(trs, tes):
        if len(a) < L: a = np.concatenate([np.full(L - len(a), a[0], np.float32), a])
        test_series.append(np.concatenate([a[-L:], b]))
    series = {"train": trs, "test": test_series}
    win = {"train": _windows(trs, L, H, max(1, H // 2), caps.get("train")),
           "test": np.array([(i, 0) for i in range(len(test_series))], dtype=int)}
    return WTask(name=freq, kind="short", L=L, H=H, series=series, win=win, meta=dict(series=len(trs)))


def _anomaly_arrays(root, name):
    d = os.path.join(root, name)
    if name in ("SMD", "MSL", "SMAP"):
        tr = np.load(os.path.join(d, f"{name}_train.npy")); te = np.load(os.path.join(d, f"{name}_test.npy"))
        lab = np.load(os.path.join(d, f"{name}_test_label.npy"))
    elif name == "PSM":
        tr = _read_csv(os.path.join(d, "train.csv"))[:, 1:]; te = _read_csv(os.path.join(d, "test.csv"))[:, 1:]
        lab = _read_csv(os.path.join(d, "test_label.csv"))[:, 1:]
    elif name == "SWaT":
        tr = _read_csv(os.path.join(d, "swat_train2.csv"))[:, :-1]
        t2 = _read_csv(os.path.join(d, "swat2.csv")); te, lab = t2[:, :-1], t2[:, -1]
    else:
        raise KeyError(name)
    return _fill(tr), _fill(te), np.asarray(lab).reshape(len(te), -1)[:, -1].astype(int)


def load_anomaly(root, name, L, caps, max_test_points=None):
    tr, te, lab = _anomaly_arrays(root, name)
    if max_test_points: te, lab = te[:max_test_points], lab[:max_test_points]
    n = (len(te) // L) * L
    te, lab = te[:n], lab[:n]
    tr, te = _standardise(tr, te)
    series = {"train": [tr[:, c].copy() for c in range(tr.shape[1])], "test": [te[:, c].copy() for c in range(te.shape[1])]}
    win = {"train": _windows(series["train"], L, 0, max(1, L // 10), caps.get("train")),
           "test": np.array([(c, t) for c in range(te.shape[1]) for t in range(0, n, L)], dtype=int)}
    return WTask(name=name, kind="anomaly", L=L, H=0, series=series, win=win,
                 meta=dict(channels=tr.shape[1], labels=lab, ratio=ANOMALY_RATIO.get(name, 1.0), test_points=n))


def read_ts(path):
    """Minimal reader of the UEA .ts format: header lines, then one sample per line, 'dim1:dim2:...:label'."""
    X, y, data = [], [], False
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"): continue
            if not data:
                data = line.lower().startswith("@data"); continue
            *dims, lab = line.split(":")
            X.append([np.array([float(v) if v not in ("?", "NaN", "nan") else np.nan for v in d.split(",")], np.float32) for d in dims])
            y.append(lab.strip())
    return X, y


def _stack(X, Lmax):
    out = np.zeros((len(X), len(X[0]), Lmax), np.float32)
    for i, dims in enumerate(X):
        for c, v in enumerate(dims):
            v = _fill(v)[:, 0][:Lmax]
            out[i, c, :len(v)] = v
            out[i, c, len(v):] = v[-1] if len(v) else 0.0
    return out


def load_uea(root, name, max_len=512, max_channels=None):
    Xtr, ytr = read_ts(os.path.join(root, name, f"{name}_TRAIN.ts"))
    Xte, yte = read_ts(os.path.join(root, name, f"{name}_TEST.ts"))
    Lmax = max(len(v) for X in (Xtr, Xte) for s in X for v in s)
    xtr, xte = _stack(Xtr, Lmax), _stack(Xte, Lmax)
    if max_channels and xtr.shape[1] > max_channels:
        ch = _even(xtr.shape[1], max_channels); xtr, xte = xtr[:, ch], xte[:, ch]
    if Lmax > max_len:
        g = np.linspace(0, Lmax - 1, max_len)
        xtr = np.stack([[np.interp(g, np.arange(Lmax), c) for c in s] for s in xtr]).astype(np.float32)
        xte = np.stack([[np.interp(g, np.arange(Lmax), c) for c in s] for s in xte]).astype(np.float32)
    classes = sorted(set(ytr))
    to = {c: i for i, c in enumerate(classes)}
    return CTask(name=name, kind="classification", x=dict(train=xtr, test=xte),
                 y=dict(train=np.array([to[c] for c in ytr]), test=np.array([to.get(c, -1) for c in yte])), K=len(classes),
                 meta=dict(channels=xtr.shape[1], length=xtr.shape[-1], classes=len(classes)), L=xtr.shape[-1])


# ----------------------------------------------------------------------------------------------- synthetic (smoke test)
def synthetic(kind, name, L, H, caps, ratio=None, seed=0):
    rng = np.random.default_rng([seed, sum(map(ord, name)), int((ratio or 0) * 1000), H])
    if kind == "classification":
        K, C, N = 3, 2, 90
        def make(n):
            y = rng.integers(0, K, n)
            t = np.arange(L)
            x = np.stack([[np.sin(2 * np.pi * t / (8 + 6 * k + c)) + rng.normal(0, 0.6, L) for c in range(C)] for k in y])
            return x.astype(np.float32), y
        (xtr, ytr), (xte, yte) = make(N), make(N)
        return CTask(name=name, kind=kind, x=dict(train=xtr, test=xte), y=dict(train=ytr, test=yte), K=K,
                     meta=dict(channels=C, length=L, classes=K), L=L)
    per = rng.choice([12, 24, 36])
    T = 1600
    def series(n, off):
        t = np.arange(T) + off
        return [(np.sin(2 * np.pi * t / per + c) * (1 + 0.3 * c) + 0.002 * t + rng.normal(0, 0.3, T)).astype(np.float32) for c in range(n)]
    tr, va, te = series(3, 0), series(3, T), series(3, 2 * T)
    if kind == "anomaly":
        lab = np.zeros(T, int)
        for s in rng.choice(T - 20, 8, replace=False):
            lab[s:s + 10] = 1
            for c in range(3): te[c][s:s + 10] += rng.normal(0, 3, 10)
        n = (T // L) * L
        te, lab = [x[:n] for x in te], lab[:n]
        S = {"train": tr, "test": te}
        win = {"train": _windows(tr, L, 0, max(1, L // 10), caps.get("train")),
               "test": np.array([(c, t) for c in range(3) for t in range(0, n, L)], dtype=int)}
        return WTask(name=name, kind=kind, L=L, H=0, series=S, win=win, meta=dict(labels=lab, ratio=5.0, channels=3, test_points=n))
    h = H if kind in ("long", "short") else 0
    S = {"train": tr, "val": va, "test": te}
    win = {s: _windows(S[s], L, h, 1 if s != "test" else max(1, L // 4), caps.get(s)) for s in S}
    task = WTask(name=name, kind=kind, L=L, H=h, series=S, win=win, meta={})
    if kind == "imputation":
        for s in S:
            m = rng.random((len(win[s]), L)) < ratio
            m[np.arange(len(m)), rng.integers(0, L, len(m))] = False
            task.masks[s] = m
    return task


# ----------------------------------------------------------------------------------------------- cells
def cells(cfg):
    """All cells of the benchmark as (cell id, kind, dataset, setting)."""
    out = []
    T = cfg["tasks"]
    for kind, spec in T.items():
        for d in spec["datasets"]:
            if kind == "long":
                out += [(f"long/{d}/{h}", kind, d, h) for h in spec["horizons"]]
            elif kind == "imputation":
                out += [(f"imputation/{d}/{r}", kind, d, r) for r in spec["ratios"]]
            else:
                out.append((f"{kind}/{d}", kind, d, None))
    return out


_CACHE = {}


def task_for(cfg, cell):
    if cell in _CACHE: return _CACHE[cell]
    cid, kind, d, setting = next(c for c in cells(cfg) if c[0] == cell)
    spec, data = cfg["tasks"][kind], cfg["data"]
    caps = dict(train=data.get("max_train_windows"), val=data.get("max_eval_windows"), test=data.get("max_eval_windows"),
                series=data.get("max_m4_series"))
    if data.get("source") == "synthetic":
        L = spec.get("input", 48)
        H = setting if kind == "long" else (spec.get("horizon", 12) if kind == "short" else 0)
        t = synthetic(kind, d, L if kind != "short" else 2 * H, H, caps, ratio=setting if kind == "imputation" else None)
    elif kind in ("long", "imputation"):
        t = load_long(data["root"], d, spec["input"], setting if kind == "long" else 0, caps, kind,
                      ratio=setting if kind == "imputation" else None)
    elif kind == "short":
        t = load_m4(data["root"], d, caps)
    elif kind == "anomaly":
        t = load_anomaly(data["root"], d, spec["input"], caps, spec.get("max_test_points"))
    elif kind == "classification":
        t = load_uea(data.get("uea_root", os.path.join(data["root"], "UEA")), d, spec.get("max_len", 512), spec.get("max_channels"))
    else:
        raise KeyError(kind)
    t.meta["cell"] = cell
    _CACHE[cell] = t
    return t

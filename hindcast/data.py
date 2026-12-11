"""Benchmark A data: GIFT-Eval series, windows, train and test ranges, and the Hindcast split.

A window is (series index, t): context s[t-C:t] and horizon s[t:t+H]. Every series is split in time: the last
max(test_frac * n, H) points are the test range, the rest is the training range. Errors are scaled by the seasonal
naive error of the training range (MASE).
"""
import math, os
from dataclasses import dataclass, field

import numpy as np
import torch

GIFT_KEYS = {
    "kdd_cup": "kdd_cup_2018_with_missing/H",
    "bizitobs_l2c": "bizitobs_l2c/5T",
    "bizitobs_app": "bizitobs_application",
    "electricity": "electricity/H",
    "solar": "solar/H",
    "sz_taxi": "SZ_TAXI/15T",
    "jena_weather": "jena_weather/10T",
    "ett2": "ett2/H",
    "bitbrains_rnd": "bitbrains_rnd/5T",
    "loop_seattle": "LOOP_SEATTLE/5T",
}
DISPLAY = {"kdd_cup": "KDD Cup", "bizitobs_l2c": "BizITObs-L2C", "bizitobs_app": "BizITObs-App", "electricity": "Electricity",
           "solar": "Solar", "sz_taxi": "SZ-Taxi", "jena_weather": "Jena", "ett2": "ETT2", "bitbrains_rnd": "Bitbrains", "loop_seattle": "Loop"}

_BASE_SEASON = {"S": 3600, "T": 1440, "MIN": 1440, "H": 24, "D": 1, "W": 1, "M": 12, "B": 5, "Q": 4}


def seasonality(freq):
    import re
    m = re.match(r"^(\d*)\s*([A-Za-z]+)", str(freq))
    if not m: return 1
    n = int(m.group(1)) if m.group(1) else 1
    unit = m.group(2).upper()
    unit = {"MIN": "T", "MS": "M", "ME": "M", "QS": "Q", "QE": "Q", "A": "Y", "Y": "Y", "AS": "Y"}.get(unit, unit)
    base = _BASE_SEASON.get(unit, 1)
    q, r = divmod(base, n)
    return q if (r == 0 and q > 0) else 1


def _clean(x):
    """Fill missing values by linear interpolation, then by the series mean."""
    x = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(x)
    if bad.all(): return None
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x.astype(np.float32)


FULL_LENGTHS = {}


def full_train_windows(name, C, H, test_frac=0.1):
    """Training windows of one epoch over every series of the dataset (stride H), as when fine-tuning on the full data."""
    n_win = 0
    for n in FULL_LENGTHS.get(name, []):
        ts = n - max(int(round(test_frac * n)), H)
        if ts - H >= C: n_win += (ts - H - C) // H + 1
    return n_win


def load_series(cfg_data, name, seed=0):
    """Return (list of 1-D float32 arrays, freq string) for one dataset."""
    src = cfg_data.get("source", "gifteval")
    if src == "synthetic":
        return synthetic_series(name, cfg_data.get("synthetic", {}), seed)
    import datasets
    root = cfg_data["root"]
    ds = datasets.load_from_disk(os.path.join(root, GIFT_KEYS.get(name, name))).with_format("numpy")
    freq = str(ds[0]["freq"])
    out = []
    for row in ds:
        tgt = np.asarray(row["target"], dtype=np.float64)
        rows = tgt if tgt.ndim == 2 else tgt[None]
        for r in rows:
            c = _clean(r)
            if c is not None and len(c) > 0: out.append(c)
    FULL_LENGTHS[name] = [len(c) for c in out]
    rng = np.random.default_rng(seed)
    cap = cfg_data.get("max_series")
    if cap and len(out) > cap:
        keep = np.sort(rng.choice(len(out), cap, replace=False))
        out = [out[i] for i in keep]
    return out, freq


def synthetic_series(name, scfg, seed):
    """Small seasonal series with drift, for smoke tests."""
    from .utils import stable_hash
    rng = np.random.default_rng(stable_hash(name) % 10_000 + seed)
    n, k = scfg.get("length", 1200), scfg.get("series", 3)
    out = []
    for _ in range(k):
        t = np.arange(n)
        p = rng.choice([12, 24, 48])
        x = rng.uniform(0.5, 2) * np.sin(2 * np.pi * t / p) + 0.002 * rng.normal() * t + 0.3 * rng.normal(size=n).cumsum() * 0.05
        out.append((x + rng.normal(0, 0.2, n) + 5).astype(np.float32))
    return out, "H"


@dataclass
class TaskData:
    """One dataset at one horizon: series, windows, scales and splits."""
    name: str
    series: list
    freq: str
    C: int
    H: int
    test_start: np.ndarray
    scale: np.ndarray
    train: np.ndarray
    test: np.ndarray
    meta: dict = field(default_factory=dict)

    # ---- tensors ----
    def batch(self, windows, H=None):
        H = self.H if H is None else H
        ctx = np.stack([self.series[s][t - self.C:t] for s, t in windows])
        fut = np.stack([self.series[s][t:t + H] for s, t in windows])
        return torch.from_numpy(ctx), torch.from_numpy(fut)

    def scales(self, windows):
        return torch.tensor([self.scale[s] for s, _ in windows], dtype=torch.float32)

    # ---- Hindcast split ----
    def split(self, future_frac=0.15, gap=None, max_future=128, stride=None, fewshot=None, seed=0, mode="walk"):
        """Past windows P and future windows F inside the training range."""
        gap = self.H if gap is None else gap
        rng = np.random.default_rng(seed)
        if fewshot:
            pool = self.train[np.linspace(0, len(self.train) - 1, min(fewshot, len(self.train))).astype(int)]
            if mode == "walk":
                n_f = max(1, int(round(future_frac * len(pool))))
                order = np.argsort([t / self.test_start[s] for s, t in pool], kind="stable")
                P, F = pool[order[:-n_f]], pool[order[-n_f:]]
                return P, F
            return self._other_split(pool, future_frac, max_future, rng, mode)
        if mode != "walk":
            return self._other_split(self.train, future_frac, max_future, rng, mode)
        P, F = [], []
        stride = stride or max(1, self.H // 4)
        for s in range(len(self.series)):
            ts = self.test_start[s]
            cut = int((1 - future_frac) * ts)
            cut = min(cut, ts - self.H)
            for t in range(max(cut, self.C), ts - self.H + 1, stride): F.append((s, t))
            mine = self.train[self.train[:, 0] == s]
            P += [tuple(w) for w in mine if w[1] + self.H <= cut - gap]
        P, F = np.array(P, dtype=int).reshape(-1, 2), np.array(F, dtype=int).reshape(-1, 2)
        if len(F) > max_future:
            F = F[np.linspace(0, len(F) - 1, max_future).astype(int)]
        return P, F

    def _other_split(self, pool, future_frac, max_future, rng, mode):
        idx = rng.permutation(len(pool))
        n_f = max(1, int(round(future_frac * len(pool))))
        if mode == "insample":
            P = pool
            F = pool[np.sort(idx[:min(n_f, max_future)])]
        else:
            P, F = pool[np.sort(idx[n_f:])], pool[np.sort(idx[:min(n_f, max_future)])]
        return P, F


def build_task(series, freq, name, C, H, test_frac=0.1, stride=None, max_train=2000, seed=0):
    """Windows for one dataset and horizon. Series too short for one train and one test window are dropped."""
    m = seasonality(freq)
    keep, ts_list, scales, train, test = [], [], [], [], []
    stride = stride or H
    for x in series:
        n = len(x)
        n_test = max(int(round(test_frac * n)), H)
        ts = n - n_test
        if ts - H < C or n < C + H: continue
        tr = x[:ts]
        mm = m if len(tr) > m + 1 else 1
        sc = float(np.mean(np.abs(tr[mm:] - tr[:-mm]))) if len(tr) > mm else 1.0
        sid = len(keep)
        keep.append(x); ts_list.append(ts); scales.append(max(sc, 1e-8))
        train += [(sid, t) for t in range(C, ts - H + 1, stride)]
        test += [(sid, t) for t in range(ts, n - H + 1, H)]
    if not keep:
        return None
    train, test = np.array(train, dtype=int), np.array(test, dtype=int)
    if len(train) > max_train:
        train = train[np.linspace(0, len(train) - 1, max_train).astype(int)]
    return TaskData(name, keep, freq, C, H, np.array(ts_list), np.array(scales, dtype=np.float32), train, test,
                    meta=dict(season=m, n_series=len(keep), n_train=len(train), n_test=len(test)))


def tasks_for(cfg, dataset, horizon, seed=0, _cache={}):
    """TaskData for a (dataset, horizon name) pair from the config, or None if the data are too short."""
    key = (dataset, cfg["data"].get("source"), cfg["data"].get("max_series"))
    if key not in _cache:
        _cache[key] = load_series(cfg["data"], dataset, seed)
    series, freq = _cache[key]
    C, H = cfg["data"]["horizons"][horizon]
    return build_task(series, freq, dataset, C, H, cfg["data"].get("test_frac", 0.1), cfg["data"].get("train_stride"),
                      cfg["data"].get("max_train_windows", 2000), seed)

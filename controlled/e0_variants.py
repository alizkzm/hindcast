"""Design choices of Hindcast on the controlled study. Reuses the fine-tuned ground truth in figdata/e0_rows.csv, so no
new fine-tuning is run. Writes figdata/e0_variants.csv with one row per configuration, model, target, learning rate."""
import argparse, csv, math, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e0_hindcast import C, H, OUT, target_series, make, pretrain, flat, gradients, update, l1_line, put


def build(k, drift, length=3000, stride=2):
    rng = np.random.default_rng(1000 + k)
    raw = target_series(rng, length, drift); n_tr = int(0.9 * length)
    mu, sd = raw[:n_tr].mean(), raw[:n_tr].std() + 1e-8
    return torch.tensor((raw - mu) / sd, dtype=torch.float32), np.arange(0, n_tr - C - H + 1, stride)


def sub(a, n):
    return a[np.linspace(0, len(a) - 1, min(len(a), n)).astype(int)]


def score(m, th, s, past, fut, grng, budgets, B=16):
    g, d = gradients(m, s, past, grng, B=B)
    x, y = make(s, fut)
    with torch.no_grad(): r = (y - m(x)).numpy()
    u = update(m, th, d, x).numpy()
    e2, a, c = float((r ** 2).mean()), float((r * u).mean()), float((u ** 2).mean()) + 1e-18
    s2 = max(a / c, 0.0)
    out = dict(e2=e2, a=a, c=c, s2=s2, free=e2 - s2 * a)
    s1 = l1_line(r, u)
    for lr, b in budgets.items():
        sb = min(s2, b); out[f"bud_{lr:g}"] = e2 - 2 * sb * a + sb * sb * c
        with torch.no_grad():
            put(m, th - min(s1, b) * d); out[f"exact_{lr:g}"] = float((y - m(x)).abs().mean()); put(m, th)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--targets", type=int, default=30); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rows", default="e0_rows.csv"); ap.add_argument("--out", default="e0_variants.csv"); ap.add_argument("--core", action="store_true")
    args = ap.parse_args(); torch.set_num_threads(args.threads)
    gt = pd.read_csv(os.path.join(OUT, args.rows))
    zoo = pretrain(np.random.default_rng(0), 0, os.path.join(OUT, "zoo.pt"))
    rows, t0 = [], time.time()
    gap_w = lambda stride=2: int(math.ceil((C + H) / stride))
    for k in sorted(gt.target.unique())[:args.targets]:
        k = int(k); gk = gt[gt.target == k]; drift = float(gk.drift.iloc[0])
        s, tr = build(k, drift); n = len(tr); gap = gap_w()
        budgets = {float(l): float(l) * int(gk[gk.lr == l].steps.iloc[0]) for l in gk.lr.unique()}
        def wf(f):
            cut = int(f * n); return tr[:cut], sub(tr[cut + gap:], 128)
        last = sub(tr[int(0.9 * n):], 128)
        perm = np.random.default_rng(k).permutation(tr)
        configs = {f"walk-forward, {int(100 * f)}/{100 - int(100 * f)}": wf(f) for f in (0.5, 0.7, 0.85)}
        configs["all windows, last 10\\% scored"] = (tr, last)
        configs["shuffled 70/30"] = (perm[:int(0.7 * n)], sub(perm[int(0.7 * n):], 128))
        configs["shuffled, last 10\\% scored"] = (np.setdiff1d(tr, last), last)
        for name, m in zoo.items():
            th = flat(m); grng = np.random.default_rng(k * 11 + 5)
            for cname, (p, f) in configs.items():
                rows.append(dict(cfg=cname, model=name, target=k, drift=drift, **score(m, th, s, p, f, grng, budgets)))
            if args.core: continue
            fold = []
            for a_, b_ in ((0.5, 0.67), (0.67, 0.83), (0.83, 1.0)):
                p = tr[:int(a_ * n)]; f = sub(tr[int(a_ * n) + gap:int(b_ * n)], 64)
                fold.append(score(m, th, s, p, f, grng, budgets))
            avg = {kk: float(np.mean([x[kk] for x in fold])) for kk in fold[0]}
            rows.append(dict(cfg="rolling origin, 3 folds", model=name, target=k, drift=drift, **avg))
            p, f = wf(0.85)
            for B in (1, 4, 64):
                rows.append(dict(cfg=f"batches B={B}", model=name, target=k, drift=drift, **score(m, th, s, p, f, grng, budgets, B=B)))
            for nf in (8, 32):
                rows.append(dict(cfg=f"future windows {nf}", model=name, target=k, drift=drift, **score(m, th, s, p, sub(f, nf), grng, budgets)))
        print(f"target {k}  {time.time() - t0:.0f}s", flush=True)
        with open(os.path.join(OUT, args.out), "w", newline="") as fh:
            keys = list(dict.fromkeys(x for r in rows for x in r))
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

"""E0: controlled study of Hindcast on CPU (real numbers, no foundation models).

A zoo of small forecasters of different architectures is pretrained on a source family of synthetic series, then really
fine-tuned on shifted and drifting target series. Every label-free or self-labelled score is computed before fine-tuning
from the target training range only, and compared with the true test MASE after fine-tuning.

Usage:  python controlled/e0_hindcast.py --targets 24 --seeds 2
Writes: figdata/e0_rows.csv (one row per model, target, learning rate) and figdata/e0_line.csv (linearization check).
"""
import argparse, copy, csv, math, os, time
import numpy as np, torch, torch.nn as nn

C, H = 96, 24
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "figdata")


# ------------------------------------------------- series ------------------------------------------------------------
def source_series(rng, T, narrow=False):
    p1 = 24 if narrow else rng.choice([24, 48])
    a1, a2 = rng.uniform(0.5, 2.0), rng.uniform(0.0, 1.0)
    phi, sig = rng.uniform(0.3, 0.8), rng.uniform(0.1, 0.4)
    t = np.arange(T)
    e = np.zeros(T)
    for i in range(1, T): e[i] = phi * e[i - 1] + sig * rng.normal()
    return a1 * np.sin(2 * np.pi * t / p1 + rng.uniform(0, 6.28)) + a2 * np.sin(2 * np.pi * t / 168 + rng.uniform(0, 6.28)) + e


def target_series(rng, T, drift):
    """Periods outside the source family; drift in [0, 1] controls how much the dynamics change over time."""
    p1 = rng.choice([12, 18, 24, 36, 48, 72, 96])
    p2 = rng.choice([6, 8, 168, 336])
    a1, a2 = rng.uniform(0.5, 2.0), rng.uniform(0.2, 1.2)
    phi, sig = rng.uniform(0.2, 0.9), rng.uniform(0.1, 0.6)
    t = np.arange(T, dtype=float)
    freq = (1 / p1) * (1 + drift * rng.uniform(0.2, 0.6) * rng.choice([-1, 1]) * t / T)
    phase = 2 * np.pi * np.cumsum(freq)
    amp = a1 * (1 + drift * rng.uniform(0.5, 1.5) * rng.choice([-1, 1]) * (t / T) * 0.6)
    level = np.zeros(T)
    for _ in range(int(round(3 * drift))):
        level[rng.integers(T // 4, T - T // 8):] += rng.normal(0, 1.0)
    e = np.zeros(T)
    for i in range(1, T): e[i] = phi * e[i - 1] + sig * rng.normal()
    return amp * np.sin(phase) + a2 * np.sin(2 * np.pi * t / p2 + rng.uniform(0, 6.28)) + level + e


def make(s, idx):
    idx = torch.as_tensor(idx)
    return s[idx[:, None] + torch.arange(C)], s[idx[:, None] + C + torch.arange(H)]


# ------------------------------------------------- models ------------------------------------------------------------
class Base(nn.Module):
    def norm(self, x):
        m, sd = x.mean(1, keepdim=True), x.std(1, keepdim=True) + 1e-4
        return (x - m) / sd, m, sd
    def forward(self, x):
        z, m, sd = self.norm(x)
        return self.head(self.enc(z)[1]) * sd + m
    def layers(self, x):
        return self.enc(self.norm(x)[0])


class MLP(Base):
    def __init__(self, h, n):
        super().__init__()
        self.net = nn.ModuleList([nn.Linear(C if i == 0 else h, h) for i in range(n)])
        self.head = nn.Linear(h, H)
    def enc(self, z):
        first = None
        for lin in self.net:
            z = torch.relu(lin(z))
            first = z if first is None else first
        return first, z


class TCN(Base):
    def __init__(self, ch, n):
        super().__init__()
        self.conv = nn.ModuleList([nn.Conv1d(1 if i == 0 else ch, ch, 3, dilation=2 ** i, padding=2 ** i) for i in range(n)])
        self.head = nn.Linear(ch, H)
    def enc(self, z):
        z = z[:, None]; first = None
        for i, c in enumerate(self.conv):
            y = torch.relu(c(z)); z = y + z if i > 0 else y
            first = z[:, :, ::4].flatten(1) if first is None else first
        return first, z[:, :, -1]


class GRU(Base):
    def __init__(self, h):
        super().__init__()
        self.emb, self.gru, self.head = nn.Linear(1, h), nn.GRU(h, h, batch_first=True), nn.Linear(h, H)
    def enc(self, z):
        e = self.emb(z[:, :, None])
        return e[:, ::8].flatten(1), self.gru(e)[1][0]


class Patch(Base):
    def __init__(self, d, n, p=12):
        super().__init__()
        self.p, self.emb = p, nn.Linear(p, d)
        self.pos = nn.Parameter(torch.zeros(1, C // p, d))
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True)
        self.tr = nn.TransformerEncoder(layer, n, enable_nested_tensor=False)
        self.head = nn.Linear(d * (C // p), H)
    def enc(self, z):
        e = self.emb(z.unfold(1, self.p, self.p)) + self.pos
        return e.flatten(1), self.tr(e).flatten(1)


ZOO = {
    "MLP-S/short": (lambda: MLP(64, 2), 200, False), "MLP-S/long": (lambda: MLP(64, 2), 1500, False),
    "MLP-L/long": (lambda: MLP(256, 3), 1500, False), "MLP-L/narrow": (lambda: MLP(256, 3), 1500, True),
    "TCN-S/short": (lambda: TCN(16, 4), 200, False), "TCN-S/long": (lambda: TCN(16, 4), 1000, False),
    "TCN-L/long": (lambda: TCN(32, 6), 1000, False), "TCN-L/narrow": (lambda: TCN(32, 6), 1000, True),
    "GRU-S/short": (lambda: GRU(24), 200, False), "GRU-S/long": (lambda: GRU(24), 800, False),
    "GRU-L/long": (lambda: GRU(64), 800, False),
    "PT-S/short": (lambda: Patch(32, 2), 200, False), "PT-S/long": (lambda: Patch(32, 2), 1000, False),
    "PT-L/long": (lambda: Patch(64, 3), 1000, False), "PT-L/narrow": (lambda: Patch(64, 3), 1000, True),
}


def pretrain(rng, seed, cache):
    if os.path.exists(cache):
        states = torch.load(cache, weights_only=True)
        zoo = {}
        for name, (ctor, _, _) in ZOO.items():
            zoo[name] = ctor(); zoo[name].load_state_dict(states[name])
        return zoo
    zoo = {}
    for narrow in (False, True):
        pool = torch.tensor(np.stack([source_series(rng, 600, narrow) for _ in range(200)]), dtype=torch.float32)
        for j, (name, (ctor, steps, nar)) in enumerate(ZOO.items()):
            if nar != narrow: continue
            torch.manual_seed(seed + j)
            m = ctor(); opt = torch.optim.Adam(m.parameters(), 1e-3)
            for _ in range(steps):
                row = torch.as_tensor(rng.integers(0, len(pool), 64))
                col = torch.as_tensor(rng.integers(0, 600 - C - H, 64))
                x = pool[row[:, None], col[:, None] + torch.arange(C)]
                y = pool[row[:, None], col[:, None] + C + torch.arange(H)]
                opt.zero_grad(); ((m(x) - y) ** 2).mean().backward(); opt.step()
            zoo[name] = m
            print("pretrained", name, flush=True)
    torch.save({k: v.state_dict() for k, v in zoo.items()}, cache)
    return zoo


# ------------------------------------------------- hindcast ----------------------------------------------------------
def flat(m): return torch.cat([p.detach().view(-1) for p in m.parameters()])
def put(m, v):
    k = 0
    for p in m.parameters():
        n = p.numel(); p.data.copy_(v[k:k + n].view_as(p)); k += n


def gradients(m, s, pool, rng, B=16, bs=32):
    """Mean mini-batch gradient on past windows, and the first-step direction of Adam built from it."""
    mean, sq = 0.0, 0.0
    for _ in range(B):
        x, y = make(s, rng.choice(pool, min(bs, len(pool)), replace=False))
        m.zero_grad(); ((m(x) - y) ** 2).mean().backward()
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).view(-1) for p in m.parameters()])
        mean = mean + g; sq = sq + g ** 2
    mean, sq = mean / B, sq / B
    return mean, mean / (sq.sqrt() + 1e-8)


@torch.no_grad()
def update(m, th, d, x):
    """u = d f(theta - s d) / d s at s = 0, by a central difference (no backward through the forecast)."""
    eps = 1e-4 / max(d.abs().max().item(), 1e-12)
    put(m, th - eps * d); a = m(x)
    put(m, th + eps * d); b = m(x)
    put(m, th)
    return (a - b) / (2 * eps)


def l1_line(r, u):
    """argmin_s mean |r - s u| for s >= 0: a weighted median of r_i / u_i with weights |u_i|."""
    r, u = r.ravel(), u.ravel()
    ok = np.abs(u) > 1e-12
    if not ok.any(): return 0.0
    t, w = r[ok] / u[ok], np.abs(u[ok])
    o = np.argsort(t); c = np.cumsum(w[o])
    return max(float(t[o][np.searchsorted(c, 0.5 * c[-1])]), 0.0)


def line_scores(r, u, budget=None):
    """Predicted error along the ray, in L2 (closed form) and L1 (weighted median)."""
    e2, e1 = float((r ** 2).mean()), float(np.abs(r).mean())
    a, c = float((r * u).mean()), float((u ** 2).mean()) + 1e-18
    rho = a / math.sqrt(c * e2 + 1e-18)
    s2 = max(a / c, 0.0); s1 = l1_line(r, u)
    out = dict(e2=e2, e1=e1, rho=rho, s2=s2, s1=s1, l2_free=e2 * (1 - max(rho, 0.0) ** 2),
               l1_free=float(np.abs(r - s1 * u).mean()))
    if budget is not None:
        b2, b1 = min(s2, budget), min(s1, budget)
        out.update(l2_bud=e2 - 2 * b2 * a + b2 * b2 * c, l1_bud=float(np.abs(r - b1 * u).mean()), b1=b1)
    return out


# ------------------------------------------------- feature baselines -------------------------------------------------
def logme(H_, Y):
    N, D = H_.shape
    U, s, _ = np.linalg.svd(H_, full_matrices=False)
    sig = s ** 2; ev = []
    for k in range(Y.shape[1]):
        y = Y[:, k]; z = U.T @ y; a, b = 1.0, 1.0
        for _ in range(11):
            g = (b * sig / (a + b * sig)).sum()
            m2 = (b ** 2 * sig * z ** 2 / (a + b * sig) ** 2).sum()
            res = (y ** 2).sum() - (z ** 2).sum() + ((a * z / (a + b * sig)) ** 2).sum()
            a, b = g / (m2 + 1e-12), (N - g) / (res + 1e-12)
        ev.append((D / 2 * np.log(a) + N / 2 * np.log(b) - N / 2 * np.log(2 * np.pi) - b / 2 * res - a / 2 * m2
                   - 0.5 * np.log(a + b * sig).sum()) / N)
    return float(np.mean(ev))


def center(K):
    return K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()


def rbf(X):
    d = ((X[:, None] - X[None]) ** 2).sum(-1); med = np.median(d[d > 0]) if (d > 0).any() else 1.0
    return np.exp(-d / (2 * med + 1e-12))


def feature_scores(m, s, idx):
    x, y = make(s, idx)
    with torch.no_grad():
        h1, h = m.layers(x)
        ma = torch.nn.functional.avg_pool1d(x[:, None], 25, 1, 12, count_include_pad=False)[:, 0]
        t = m.layers(ma)[1]
    h1, h, t, Y = (v.numpy().astype(np.float64) for v in (h1, h, t, y))
    h_c, t_c, Yc = h - h.mean(0), t - t.mean(0), Y - Y.mean(0)
    ridge = np.linalg.solve(h_c.T @ h_c + 1e-2 * len(h) * np.eye(h.shape[1]), h_c.T @ Yc)
    reg = -float(((h_c @ ridge - Yc) ** 2).mean())
    Kh, Ky = center(h_c @ h_c.T), center(Yc @ Yc.T)
    lfc = float((Kh * Ky).sum() / (np.linalg.norm(Kh) * np.linalg.norm(Ky) + 1e-12))
    lme = logme(h_c, Yc)
    uh = np.linalg.svd(h_c, full_matrices=False)[0][:, 0]
    ut, st, _ = np.linalg.svd(t_c, full_matrices=False)
    dl = abs(float(np.corrcoef(uh, ut[:, 0])[0, 1]))
    pl = float(st[0] / (st.sum() + 1e-12))
    K, L = center(rbf(h1)), center(rbf(h))
    ta = float((K * L).sum() / (np.linalg.norm(K) * np.linalg.norm(L) + 1e-12))
    return dict(regscore=reg, lfc=lfc, logme=lme, tp_dl=dl, tp_pl=pl, tp_ta=ta)


# ------------------------------------------------- one target --------------------------------------------------------
def fine_tune(m0, s, train_idx, lr, seed, bs=32):
    m = copy.deepcopy(m0); opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=0.0)
    rng = np.random.default_rng(seed); order = rng.permutation(train_idx)
    steps = 0
    for k in range(0, len(order) - bs + 1, bs):
        x, y = make(s, order[k:k + bs])
        opt.zero_grad(); ((m(x) - y) ** 2).mean().backward(); opt.step(); steps += 1
    return m, steps


@torch.no_grad()
def mae(m, s, idx):
    x, y = make(s, idx)
    return float((m(x) - y).abs().mean())


def run_target(zoo, k, drift, lrs, seeds, rows, line, args):
    rng = np.random.default_rng(1000 + k)
    T = args.length; n_tr = int(0.9 * T)
    raw = target_series(rng, T, drift)
    mu, sd = raw[:n_tr].mean(), raw[:n_tr].std() + 1e-8
    s = torch.tensor((raw - mu) / sd, dtype=torch.float32)
    scale = float(s[1:n_tr].sub(s[:n_tr - 1]).abs().mean())
    train_idx = np.arange(0, n_tr - C - H + 1, args.stride)
    test_idx = np.arange(n_tr - C, T - C - H + 1, H)
    cut = int(0.7 * len(train_idx)); gap = int(math.ceil((C + H) / args.stride))
    past = train_idx[:cut]; future = train_idx[cut + gap:]
    fut = future[np.linspace(0, len(future) - 1, min(len(future), 128)).astype(int)]
    near = train_idx[cut:]
    near = near[np.linspace(0, len(near) - 1, min(len(near), 128)).astype(int)]
    perm = np.random.default_rng(k).permutation(train_idx)
    sh_p, sh_f = perm[:cut], perm[cut:cut + 128]
    feat_idx = train_idx[np.linspace(0, len(train_idx) - 1, min(len(train_idx), 256)).astype(int)]
    for name, m0 in zoo.items():
        th = flat(m0); r_s = {}
        grng = np.random.default_rng(k * 7 + 3)
        g_sgd, d_adam = gradients(m0, s, past, grng)
        g_sh, d_sh = gradients(m0, s, sh_p, grng)
        xf, yf = make(s, fut)
        with torch.no_grad(): r = (yf - m0(xf)).numpy()
        u = update(m0, th, d_adam, xf).numpy()
        u_sgd = update(m0, th, g_sgd, xf).numpy()
        xs, ys = make(s, sh_f)
        with torch.no_grad(): rsh = (ys - m0(xs)).numpy()
        ush = update(m0, th, d_sh, xs).numpy()
        xn, yn = make(s, near)
        with torch.no_grad(): rn = (yn - m0(xn)).numpy()
        un = update(m0, th, d_adam, xn).numpy()
        ins = past[np.linspace(0, len(past) - 1, 128).astype(int)]
        xi, yi = make(s, ins)
        with torch.no_grad(): ri = (yi - m0(xi)).numpy()
        ui = update(m0, th, d_adam, xi).numpy()
        g_f, _ = gradients(m0, s, future, grng)
        agree = float(g_sgd @ g_f); inself = float(g_sgd @ g_sgd); shuf = float(g_sh @ gradients(m0, s, sh_f, grng)[0])
        drift_term = 0.25 * float(((g_sgd - g_f) ** 2).sum())
        fs = feature_scores(m0, s, feat_idx)
        base = dict(model=name, target=k, drift=drift, n_params=len(th), scale=scale, agree=agree, inself=inself, shuf=shuf,
                    drift_term=drift_term, gnorm=float(g_sgd.norm()), **fs)
        ls = line_scores(r, u)
        lq = dict(sgd_l1=line_scores(r, u_sgd)["l1_free"], sgd_l2=line_scores(r, u_sgd)["l2_free"],
                  sh_l1=line_scores(rsh, ush)["l1_free"], sh_l2=line_scores(rsh, ush)["l2_free"],
                  noemb_l1=line_scores(rn, un)["l1_free"], noemb_l2=line_scores(rn, un)["l2_free"],
                  ins_l1=line_scores(ri, ui)["l1_free"], ins_l2=line_scores(ri, ui)["l2_free"],
                  ins_rho=line_scores(ri, ui)["rho"], sh_rho=line_scores(rsh, ush)["rho"])
        if k < args.line_targets:
            with torch.no_grad():
                for frac in (0.25, 0.5, 1.0, 2.0):
                    sv = frac * ls["s2"]
                    put(m0, th - sv * d_adam); e = float(((yf - m0(xf)).numpy() ** 2).mean()); put(m0, th)
                    a, c = float((r * u).mean()), float((u ** 2).mean())
                    line.append(dict(model=name, target=k, frac=frac, s=sv, e0=ls["e2"], pred=ls["e2"] - 2 * sv * a + sv * sv * c, exact=e))
        test0 = mae(m0, s, test_idx)
        for lr in lrs:
            mases, stepsv = [], 0
            for seed in range(seeds):
                mf, stepsv = fine_tune(m0, s, train_idx, lr, 100 * k + seed)
                mases.append(mae(mf, s, test_idx) / scale)
            budget = lr * stepsv
            lb = line_scores(r, u, budget)
            with torch.no_grad():
                put(m0, th - lb["b1"] * d_adam); ex = float((yf - m0(xf)).abs().mean()); put(m0, th)
            rows.append(dict(base, lr=lr, steps=stepsv, gt=float(np.mean(mases)), gt_sd=float(np.std(mases)), test0=test0 / scale,
                             e1=ls["e1"], e2=ls["e2"], rho=ls["rho"], s1=ls["s1"], s2=ls["s2"], l2_free=ls["l2_free"], l1_free=ls["l1_free"],
                             l2_bud=lb["l2_bud"], l1_bud=lb["l1_bud"], exact_bud=ex, **lq))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, default=24); ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--length", type=int, default=3000); ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--line-targets", type=int, default=6); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--lrs", type=float, nargs="*", default=[1e-4, 3e-4, 1e-3]); ap.add_argument("--tag", default="e0")
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads); torch.manual_seed(0); os.makedirs(OUT, exist_ok=True)
    t0 = time.time(); rng = np.random.default_rng(0)
    zoo = pretrain(rng, 0, os.path.join(OUT, "zoo.pt"))
    print(f"zoo of {len(zoo)} models ready after {time.time() - t0:.0f}s", flush=True)
    rows, line = [], []
    drifts = [0.0, 0.5, 1.0]
    for k in range(args.start, args.start + args.targets):
        run_target(zoo, k, drifts[k % 3], args.lrs, args.seeds, rows, line, args)
        print(f"target {k + 1 - args.start}/{args.targets}  {time.time() - t0:.0f}s", flush=True)
        for fn, data in ((f"{args.tag}_rows.csv", rows), (f"{args.tag}_line.csv", line)):
            if data:
                with open(os.path.join(OUT, fn), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print("done", time.time() - t0)

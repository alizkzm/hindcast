"""Quick test of each model adapter before a long run (a few seconds per model on a GPU).

  python scripts/check_models.py chronos-bolt-small timemoe-50m          # Benchmark A models
  python scripts/check_models.py moment-small timer-small --b            # Benchmark B models (new head)

Benchmark A checks: the fine-tuning loss is finite and has a gradient, the forecast has the right shape and is finite, the
forecast moves when the parameters move (needed for the central difference), and the block outputs used by the feature
baselines and the entropy profile exist. Benchmark B checks: tokens of the last block for inputs of several lengths, and a
gradient through them. Run each model in its own environment (envs/).
"""
import argparse, os, sys, time, traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from hindcast.models import load_adapter
from hindcast.utils import device


def series(n, L, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(L, dtype=torch.float32)[None] + torch.randint(0, 1000, (n, 1), generator=g)
    return 10 + 3 * torch.sin(2 * torch.pi * t / 24) + 0.5 * torch.randn(n, L, generator=g)


def check_a(ad, C=512, H=64):
    out = {}
    x = series(4, C + H)
    ctx, fut = x[:, :C], x[:, C:]
    h = ad.train_horizon(H)
    ad.module.train()
    ad.module.zero_grad(set_to_none=True)
    loss = ad.loss(ctx.to(ad.device), fut[:, :h].to(ad.device))
    loss.backward()
    g = [p.grad for p in ad.params() if p.grad is not None]
    out["loss"] = float(loss)
    out["params with grad"] = f"{len(g)}/{len(ad.params())}"
    out["grad finite"] = all(torch.isfinite(x).all().item() for x in g)
    ad.module.zero_grad(set_to_none=True)
    ad.module.eval()
    f = ad.forecast(ctx, H)
    out["forecast shape"] = tuple(f.shape)
    out["forecast finite"] = bool(torch.isfinite(f).all())
    out["forecast MAE vs truth"] = float((f - fut).abs().mean())
    snap = ad.snapshot()
    d = [torch.randn_like(p) * 1e-3 * (p.abs().mean() + 1e-8) for p in ad.params()]
    ad.move(snap, d, 1.0)
    f2 = ad.forecast(ctx, H)
    ad.restore(snap)
    out["forecast moves with parameters"] = float((f2 - f).abs().mean()) > 0
    f3 = ad.forecast(ctx, H)
    out["forecast deterministic"] = float((f3 - f).abs().max()) == 0.0
    layers = ad.layer_outputs(ctx, mode="mean")
    out["blocks"] = len(ad.blocks())
    out["block outputs"] = f"{len(layers)} x {tuple(layers[-1].shape)}"
    return out


def check_b(ad):
    out = {}
    for L in (12, 96, 100, 512):
        x = series(3, L)
        x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True)
        t = ad.tokens(x)
        out[f"tokens L={L}"] = tuple(t.shape)
    ad.module.zero_grad(set_to_none=True)
    t = ad.tokens(series(2, 96))
    t.pow(2).mean().backward()
    g = [p.grad for p in ad.params() if p.grad is not None]
    out["params with grad"] = f"{len(g)}/{len(ad.params())}"
    ad.module.zero_grad(set_to_none=True)
    out["n_params"] = ad.n_params()
    if hasattr(ad, "load_report"):
        out["missing keys"] = len(ad.load_report["missing"]); out["unexpected keys"] = len(ad.load_report["unexpected"])
        out["shape-mismatched keys"] = len(ad.load_report.get("shape_mismatch", []))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--b", action="store_true", help="Benchmark B checks (new head) instead of Benchmark A")
    args = ap.parse_args()
    dev = device()
    bad = 0
    for m in args.models:
        print(f"==== {m}", flush=True)
        t0 = time.time()
        try:
            ad = load_adapter(m, dev)
            res = check_b(ad) if args.b else check_a(ad)
            for k, v in res.items(): print(f"  {k:32s} {v}")
            fails = [k for k, v in res.items() if v is False]
            print(f"  {'OK' if not fails else 'FAILED: ' + ', '.join(fails)}  ({time.time() - t0:.1f}s)")
            bad += bool(fails)
            del ad
        except Exception:
            traceback.print_exc(); bad += 1
            print("  FAILED")
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

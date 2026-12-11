"""Ground truth: fine-tune all parameters with a recipe and measure the test MASE.

Protocol (Benchmark A, following TimeTic): AdamW, constant learning rate, batch size 32, one epoch over the training windows,
then the test MASE of the point forecast on non-overlapping test windows. Models whose loss covers a fixed horizon are trained
on the first native_horizon steps of each window. A 'grid' recipe trains every (lr, weight decay) pair on the windows that end
before the last 10% of the training range, chooses the pair with the lowest validation MASE there, and reports its test MASE.
"""
import math, time

import numpy as np
import torch


def test_errors(adapter, task, windows=None, micro=32):
    """Per-window MASE of the point forecast."""
    windows = task.test if windows is None else windows
    ctx, y = task.batch(windows)
    pred = adapter.forecast(ctx, task.H, micro=micro)
    err = (pred - y).abs().mean(-1) / task.scales(windows)
    return err.numpy()


def train(adapter, task, windows, lr, epochs, weight_decay, seed, batch_size=32, micro=None, amp=None, log=None):
    """Fine-tune in place. Returns the number of optimizer steps."""
    micro = micro or batch_size
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(adapter.params(), lr=lr, weight_decay=weight_decay)
    h = adapter.train_horizon(task.H)
    steps = 0
    adapter.module.train()
    for ep in range(epochs):
        order = rng.permutation(len(windows))
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(idx), micro):
                w = windows[idx[j:j + micro]]
                ctx, fut = task.batch(w, H=h)
                with torch.autocast(adapter.device.type, dtype=torch.bfloat16, enabled=bool(amp)):
                    loss = adapter.loss(ctx.to(adapter.device), fut.to(adapter.device))
                (loss * len(w) / len(idx)).backward()
            opt.step()
            steps += 1
            if log is not None and steps % 50 == 0:
                log(f"    step {steps}  loss {loss.item():.4f}")
    adapter.module.eval()
    return steps


def steps_per_epoch(n_windows, batch_size=32):
    return math.ceil(n_windows / batch_size)


def run_recipe(adapter, task, recipe, seed, cfg_ft, log=None):
    """Fine-tune with one recipe, evaluate, and restore the pre-trained weights. Returns a result dict."""
    snap = adapter.snapshot()
    t0 = time.time()
    bs, micro, amp = recipe.get("batch_size", 32), cfg_ft.get("micro_batch"), cfg_ft.get("amp")
    try:
        if "grid" in recipe:
            return _grid(adapter, task, recipe, seed, snap, bs, micro, amp, log, t0)
        steps = train(adapter, task, task.train, recipe["lr"], recipe.get("epochs", 1), recipe.get("weight_decay", 0.01), seed,
                      bs, micro, amp, log)
        err = test_errors(adapter, task)
        return dict(mase=float(err.mean()), err=err.tolist(), steps=steps, seconds=time.time() - t0)
    finally:
        adapter.restore(snap)
        adapter.module.eval()


def _grid(adapter, task, recipe, seed, snap, bs, micro, amp, log, t0):
    ends = np.array([t + task.H for _, t in task.train])
    lim = np.array([0.9 * task.test_start[s] for s, _ in task.train])
    fit, val = task.train[ends <= lim], task.train[task.train[:, 1] >= lim]
    if len(val) == 0 or len(fit) == 0:
        fit, val = task.train, task.train[-max(1, len(task.train) // 10):]
    best = None
    for lr in recipe["grid"]["lr"]:
        for wd in recipe["grid"]["weight_decay"]:
            adapter.restore(snap)
            train(adapter, task, fit, lr, recipe.get("epochs", 1), wd, seed, bs, micro, amp, log)
            v = float(test_errors(adapter, task, val).mean())
            if best is None or v < best[0]:
                best = (v, lr, wd, test_errors(adapter, task))
    v, lr, wd, err = best
    return dict(mase=float(err.mean()), err=err.tolist(), lr=lr, weight_decay=wd, val=v, seconds=time.time() - t0)

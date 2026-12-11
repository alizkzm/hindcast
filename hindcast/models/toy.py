"""A tiny pre-trained forecaster for CPU smoke tests. It needs no download and follows the same interface."""
import numpy as np
import torch
import torch.nn as nn

from .base import Adapter


class _Net(nn.Module):
    def __init__(self, C, H, hidden, layers):
        super().__init__()
        self.inp = nn.Linear(C, hidden)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(hidden, hidden), nn.GELU()) for _ in range(layers)])
        self.head = nn.Linear(hidden, H)

    def forward(self, z):
        h = torch.relu(self.inp(z))
        for b in self.blocks:
            h = h + b(h)
        return self.head(h)


class Toy(Adapter):
    family = "toy"
    native_horizon = 24
    max_context = 96

    def __init__(self, device="cpu", hidden=32, layers=2, pretrain_steps=200, seed=0):
        super().__init__(device)
        torch.manual_seed(seed)
        self.module = _Net(self.max_context, self.native_horizon, hidden, layers).to(self.device)
        self._pretrain(pretrain_steps, seed)

    def _norm(self, ctx):
        m, s = ctx.mean(-1, keepdim=True), ctx.std(-1, keepdim=True) + 1e-4
        return (ctx - m) / s, m, s

    def _pad(self, ctx):
        ctx = self.trim(ctx)
        if ctx.shape[-1] < self.max_context:
            ctx = torch.cat([ctx[:, :1].expand(-1, self.max_context - ctx.shape[-1]), ctx], -1)
        return ctx

    def _out(self, ctx):
        z, m, s = self._norm(self._pad(ctx))
        return self.module(z) * s + m

    def loss(self, ctx, fut):
        ctx, fut = ctx.to(self.device), fut.to(self.device)
        h = fut.shape[-1]
        z, m, s = self._norm(self._pad(ctx))
        return ((self.module(z)[:, :h] - (fut - m) / s) ** 2).mean()

    @torch.no_grad()
    def forecast_once(self, ctx, h):
        return self._out(ctx)[:, :h]

    @torch.no_grad()
    def encode(self, ctx):
        self._out(ctx)

    def _pretrain(self, steps, seed):
        if not steps: return
        rng = np.random.default_rng(seed)
        opt = torch.optim.Adam(self.module.parameters(), 1e-3)
        C, H = self.max_context, self.native_horizon
        for _ in range(steps):
            t = np.arange(C + H)[None] + rng.integers(0, 1000, (64, 1))
            p = rng.choice([24, 48], (64, 1))
            x = np.sin(2 * np.pi * t / p) * rng.uniform(0.5, 2, (64, 1)) + rng.normal(0, 0.2, (64, C + H))
            x = torch.tensor(x, dtype=torch.float32, device=self.device)
            opt.zero_grad()
            self.loss(x[:, :C], x[:, C:]).backward()
            opt.step()

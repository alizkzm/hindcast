"""TimesFM 1.0 (200M) and 2.0 (500M) through the official package, timesfm==1.3.0 with its PyTorch backend (Python 3.11).

The adapter uses the package's PyTorch module (PatchedTimeSeriesDecoder) directly: one forward pass returns, for the last input
patch, the mean and the quantiles of the next 128 points, in the units of the input (the module normalises internally).
Fine-tuning loss: mean squared error of the mean head plus the quantile loss, as in the package's fine-tuning example.
Point forecast: the mean head; longer horizons are rolled out by appending the forecast to the context.
Frequency indicator: 0 (high frequency) for every dataset of Benchmark A, which are all hourly or finer.
"""
import torch

from .base import Adapter

HPARAMS = {
    "1.0": dict(context_len=512, num_layers=20, use_positional_embedding=True),
    "2.0": dict(context_len=2048, num_layers=50, use_positional_embedding=False),
}


class TimesFM(Adapter):
    family = "timesfm"
    native_horizon = 128

    def __init__(self, device="cpu", hf_id="google/timesfm-2.0-500m-pytorch", version="2.0"):
        super().__init__(device)
        import timesfm
        hp = HPARAMS[version]
        tfm = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(backend="gpu" if self.device.type == "cuda" else "cpu", per_core_batch_size=32,
                                           horizon_len=128, **hp),
            checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=hf_id))
        self.module = tfm._model.to(self.device).float()
        self.max_context = hp["context_len"]
        self.quantiles = [0.1 * i for i in range(1, 10)]
        for p in self.module.parameters():
            p.requires_grad_(True)

    def _run(self, ctx):
        """Mean [B, 128] and quantiles [B, 128, Q] for the points after the context."""
        ctx = ctx.to(self.device, torch.float32)
        C = ctx.shape[-1]
        pad = (-C) % 32
        x = torch.cat([torch.zeros(len(ctx), pad, device=self.device), ctx], -1)
        padding = torch.cat([torch.ones(len(ctx), pad, device=self.device), torch.zeros(len(ctx), C, device=self.device)], -1)
        freq = torch.zeros(len(ctx), 1, dtype=torch.long, device=self.device)
        last = self.module(x, padding, freq)[:, -1]
        return last[..., 0], last[..., 1:]

    def loss(self, ctx, fut):
        mean, qs = self._run(self.trim(ctx))
        h = min(fut.shape[-1], mean.shape[-1])
        y = fut[:, :h].to(self.device, torch.float32)
        mse = ((mean[:, :h] - y) ** 2).mean()
        q = torch.tensor(self.quantiles[:qs.shape[-1]], device=self.device)
        e = y[..., None] - qs[:, :h]
        return mse + torch.maximum(q * e, (q - 1) * e).mean()

    @torch.no_grad()
    def forecast_once(self, ctx, h):
        return self._run(ctx)[0][:, :h]

    @torch.no_grad()
    def encode(self, ctx):
        self._run(ctx)

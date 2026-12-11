"""Time-MoE through Hugging Face remote code.

Its README asks for transformers==4.40.1. To run with a recent transformers, this adapter avoids generate() (whose cache API
changed) and uses only forward passes without cache. If the remote code still fails to import with your transformers version,
scripts/check_models.py shows it; then run Time-MoE alone in an environment with transformers==4.40.1.

Inputs are normalised by the mean and standard deviation of each context, as in the Time-MoE README.
Fine-tuning loss: the model's own autoregressive loss (Huber over its multi-horizon heads), with input_ids = window[:-1] and
labels = window[1:] on the normalised context plus horizon, as in Time-MoE's window dataset.
Point forecast: the output of the longest horizon head at the last position (what generate() does), then de-normalised;
longer horizons are rolled out.
"""
import torch

from .base import Adapter


class TimeMoE(Adapter):
    family = "time-moe"
    max_context = 3584

    def __init__(self, device="cpu", hf_id="Maple728/TimeMoE-50M"):
        super().__init__(device)
        from transformers import AutoModelForCausalLM
        self.module = AutoModelForCausalLM.from_pretrained(hf_id, trust_remote_code=True, torch_dtype=torch.float32).to(self.device)
        self.module.float()
        self.native_horizon = int(max(getattr(self.module.config, "horizon_lengths", [64])))
        cls = type(self.module)
        if "loss_function" in self.module._modules and isinstance(getattr(cls, "loss_function", None), property):
            cls.loss_function = property(lambda m: m._modules["loss_function"])

    @staticmethod
    def _stats(ctx):
        return ctx.mean(-1, keepdim=True), ctx.std(-1, keepdim=True).clamp(min=1e-6)

    def loss(self, ctx, fut):
        ctx = self.trim(ctx).to(self.device, torch.float32)
        fut = fut.to(self.device, torch.float32)
        m, s = self._stats(ctx)
        z = (torch.cat([ctx, fut], -1) - m) / s
        inp, lab = z[:, :-1].clone(), z[:, 1:].clone()
        return self.module(input_ids=inp, labels=lab, loss_masks=torch.ones_like(lab), use_cache=False).loss

    @torch.no_grad()
    def forecast_once(self, ctx, h):
        m, s = self._stats(ctx)
        z = ((ctx - m) / s).clone()
        out = self.module(input_ids=z, max_horizon_length=h, use_cache=False)
        return out.logits[:, -1, :h].reshape(len(ctx), h) * s + m

    @torch.no_grad()
    def encode(self, ctx):
        m, s = self._stats(ctx)
        self.module(input_ids=((ctx - m) / s).clone(), use_cache=False)

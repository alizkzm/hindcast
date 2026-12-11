"""Timer-XL (thuml/timer-base-84m) through Hugging Face remote code (needs transformers==4.40.1). Benchmark B only.

The model card documents generate() for forecasting; here only its blocks are used, through a forward pass on inputs normalised
per window. Run scripts/check_models.py first: the forward signature of the remote code was not verified.
"""
import torch

from .base import Adapter


class TimerXL(Adapter):
    family = "timer"
    max_context = 2880

    def __init__(self, device="cpu", hf_id="thuml/timer-base-84m"):
        super().__init__(device)
        from transformers import AutoModelForCausalLM
        self.module = AutoModelForCausalLM.from_pretrained(hf_id, trust_remote_code=True, torch_dtype=torch.float32).to(self.device)
        self.module.float()
        self.native_horizon = 96

    @torch.no_grad()
    def encode(self, x):
        x = x.to(self.device, torch.float32)
        m, s = x.mean(-1, keepdim=True), x.std(-1, keepdim=True).clamp(min=1e-6)
        z = (x - m) / s
        pad = (-z.shape[-1]) % 96
        if pad: z = torch.cat([z[:, :1].expand(-1, pad), z], -1)
        self.module(input_ids=z)

    @torch.no_grad()
    def forecast_once(self, ctx, h):
        m, s = ctx.mean(-1, keepdim=True), ctx.std(-1, keepdim=True).clamp(min=1e-6)
        out = self.module.generate((ctx - m) / s, max_new_tokens=h)
        return out[:, -h:] * s + m

    def loss(self, ctx, fut):
        raise NotImplementedError("Timer-XL is used with a new head (Benchmark B)")

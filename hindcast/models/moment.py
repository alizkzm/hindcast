"""MOMENT through the momentfm package (Benchmark B). Only the encoder is used: Benchmark B puts a new head on its tokens.

Inputs are left-padded to the fixed length of 512 with zeros, and the padding is excluded with input_mask. All parameters are
unfrozen, since the ground truth fine-tunes the whole model.
"""
import torch

from .base import Adapter


class Moment(Adapter):
    family = "moment"
    max_context = 512

    def __init__(self, device="cpu", hf_id="AutonLab/MOMENT-1-small"):
        super().__init__(device)
        from momentfm import MOMENTPipeline
        self.module = MOMENTPipeline.from_pretrained(hf_id, model_kwargs={"task_name": "embedding"})
        self.module.init()
        self.module.to(self.device).float()
        for p in self.module.parameters():
            p.requires_grad_(True)

    def _inputs(self, x):
        x = x[..., -512:]
        L = x.shape[-1]
        pad = 512 - L
        z = torch.cat([torch.zeros(len(x), pad, device=x.device), x], -1)
        mask = torch.cat([torch.zeros(len(x), pad, device=x.device), torch.ones(len(x), L, device=x.device)], -1)
        return z[:, None, :], mask

    @torch.no_grad()
    def encode(self, x):
        z, mask = self._inputs(x.to(self.device, torch.float32))
        self.module(x_enc=z, input_mask=mask)

    def loss(self, ctx, fut):
        raise NotImplementedError("MOMENT is used with a new head (Benchmark B)")

    def forecast_once(self, ctx, h):
        raise NotImplementedError("MOMENT is used with a new head (Benchmark B)")

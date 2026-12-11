"""Chronos-Bolt through the chronos-forecasting package.

Fine-tuning loss: the model's own quantile (pinball) loss, ChronosBoltModelForForecasting.forward(context, target).
Point forecast: the 0.5 quantile. Beyond the model's prediction length, the median is appended to the context and the model
is run again (a simpler rollout than ChronosBoltPipeline.predict, which feeds back every quantile).
"""
import torch

from .base import Adapter


class ChronosBolt(Adapter):
    family = "chronos-bolt"

    def __init__(self, device="cpu", hf_id="amazon/chronos-bolt-small"):
        super().__init__(device)
        from chronos import ChronosBoltPipeline
        pipe = ChronosBoltPipeline.from_pretrained(hf_id, torch_dtype=torch.float32)
        self.module = pipe.model.to(self.device)
        self.module.float()
        cc = self.module.chronos_config
        self.native_horizon = int(cc.prediction_length)
        self.max_context = int(cc.context_length)
        self.med = list(self.module.config.chronos_config["quantiles"]).index(0.5)

    def loss(self, ctx, fut):
        ctx = self.trim(ctx).to(self.device, torch.float32)
        fut = fut[:, :self.native_horizon].to(self.device, torch.float32)
        return self.module(context=ctx, target=fut).loss

    @torch.no_grad()
    def forecast_once(self, ctx, h):
        return self.module(context=ctx).quantile_preds[:, self.med, :h]

    @torch.no_grad()
    def encode(self, ctx):
        self.module(context=ctx)

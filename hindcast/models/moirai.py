"""Moirai through uni2ts, with a fixed patch size of 32.

Fine-tuning loss: negative log-likelihood of the horizon under the model's distribution, computed with MoiraiForecast._convert
and the MoiraiModule, the same packed inputs that MoiraiForecast uses for prediction (masked to prediction tokens).
Point forecast: the mean of the predicted distribution at the horizon positions (deterministic). If the distribution has no
mean, the median of 100 samples drawn with a fixed seed is used.
Moirai predicts any horizon in one pass, so there is no rollout.
"""
import torch

from .base import Adapter

PATCH = 32


class Moirai(Adapter):
    family = "moirai"
    native_horizon = 10 ** 6

    def __init__(self, device="cpu", hf_id="Salesforce/moirai-1.1-R-small"):
        super().__init__(device)
        from uni2ts.model.moirai import MoiraiModule
        self.module = MoiraiModule.from_pretrained(hf_id).to(self.device)
        self.module.float()
        self.max_context = 4000
        self._fc = {}

    def _forecaster(self, C, H):
        if (C, H) not in self._fc:
            from uni2ts.model.moirai import MoiraiForecast
            fc = MoiraiForecast(module=self.module, prediction_length=H, context_length=C, patch_size=PATCH, num_samples=100,
                                target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
            self._fc[(C, H)] = fc.to(self.device)
        return self._fc[(C, H)]

    def _packed(self, ctx, H, fut=None):
        ctx = ctx.to(self.device, torch.float32)
        B, C = ctx.shape
        fc = self._forecaster(C, H)
        past = ctx[..., None]
        obs = torch.ones_like(past, dtype=torch.bool)
        pad = torch.zeros(B, C, dtype=torch.bool, device=self.device)
        kw = {}
        if fut is not None:
            f = fut.to(self.device, torch.float32)[..., None]
            kw = dict(future_target=f, future_observed_target=torch.ones_like(f, dtype=torch.bool),
                      future_is_pad=torch.zeros(B, H, dtype=torch.bool, device=self.device))
        tgt, ob, sid, tid, vid, pm = fc._convert(PATCH, past, obs, pad, **kw)
        distr = self.module(tgt, ob, sid, tid, vid, pm, torch.ones_like(tid, dtype=torch.long) * PATCH)
        return distr, tgt, ob, pm

    def loss(self, ctx, fut):
        distr, tgt, ob, pm = self._packed(self.trim(ctx), fut.shape[-1], fut)
        lp = distr.log_prob(tgt)
        m = pm.unsqueeze(-1) & ob
        return -(lp * m).sum() / m.sum().clamp(min=1)

    @torch.no_grad()
    def forecast_once(self, ctx, h):
        distr, tgt, _, pm = self._packed(ctx, h)
        try:
            point = distr.mean
        except (NotImplementedError, AttributeError):
            gen_state = torch.random.get_rng_state()
            torch.manual_seed(0)
            point = distr.sample(torch.Size([100])).median(0).values
            torch.random.set_rng_state(gen_state)
        out = [point[b][pm[b]].reshape(-1)[:h] for b in range(len(point))]
        return torch.stack(out)

    @torch.no_grad()
    def encode(self, ctx):
        self._packed(ctx, 64)

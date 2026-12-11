"""Chronos (T5) through the chronos-forecasting package.

Fine-tuning loss: cross-entropy of the T5 model on the tokenized horizon, as in Chronos training.
Point forecast: Chronos samples tokens, which is not smooth in the parameters. We decode greedily and report the expected
value of the token distribution at each step. This forecast is deterministic and smooth, so the central difference of
Hindcast is well defined; the same forecast is used for the ground truth and for every score.
"""
import torch

from .base import Adapter


class ChronosT5(Adapter):
    family = "chronos"

    def __init__(self, device="cpu", hf_id="amazon/chronos-t5-tiny"):
        super().__init__(device)
        from chronos import ChronosPipeline
        pipe = ChronosPipeline.from_pretrained(hf_id, torch_dtype=torch.float32)
        self.tok = pipe.tokenizer
        self.cfg = pipe.model.config
        self.module = pipe.model.model.to(self.device)
        self.module.float()
        self.native_horizon = int(self.cfg.prediction_length)
        self.max_context = int(self.cfg.context_length)
        centers = self.tok.centers.float()
        n_tok, n_sp = int(self.cfg.n_tokens), int(self.cfg.n_special_tokens)
        idx = (torch.arange(n_tok) - n_sp - 1).clamp(0, len(centers) - 1)
        self.values = centers[idx].to(self.device)

    def _ctx(self, ctx):
        ids, mask, scale = self.tok.context_input_transform(ctx.detach().cpu().float())
        return ids.to(self.device), mask.to(self.device), scale.to(self.device)

    def loss(self, ctx, fut):
        ids, mask, scale = self._ctx(self.trim(ctx))
        fut = fut[:, :self.native_horizon]
        if fut.shape[-1] < self.native_horizon:
            pad = torch.full((len(fut), self.native_horizon - fut.shape[-1]), float("nan"))
            fut = torch.cat([fut.cpu(), pad], -1)
        lab, lmask = self.tok.label_input_transform(fut.detach().cpu().float(), scale.cpu())
        lab = lab.masked_fill(~lmask, -100).to(self.device)
        return self.module(input_ids=ids, attention_mask=mask, labels=lab).loss

    @torch.no_grad()
    def forecast_once(self, ctx, h):
        ids, mask, scale = self._ctx(ctx)
        out = self.module.generate(input_ids=ids, attention_mask=mask, max_new_tokens=h, min_new_tokens=h, do_sample=False,
                                   num_beams=1, output_scores=True, return_dict_in_generate=True,
                                   pad_token_id=int(self.cfg.pad_token_id), eos_token_id=int(self.cfg.eos_token_id))
        logits = torch.stack(out.scores, dim=1).float()
        logits = torch.nan_to_num(logits, neginf=-1e9)
        probs = torch.softmax(logits, dim=-1)
        return (probs @ self.values) * scale[:, None]

    @torch.no_grad()
    def encode(self, ctx):
        ids, mask, _ = self._ctx(ctx)
        start = int(self.module.config.decoder_start_token_id or 0)
        dec = torch.full((len(ids), 1), start, dtype=torch.long, device=self.device)
        self.module(input_ids=ids, attention_mask=mask, decoder_input_ids=dec)

"""Common interface for all models.

An adapter wraps one pre-trained model and exposes exactly what the paper needs:
  loss(ctx, fut)      the model's own fine-tuning loss on raw windows (fut may be cut to native_horizon)
  forecast(ctx, H)    a deterministic point forecast in raw units, with an autoregressive rollout if H > native_horizon
  encode(ctx)         a forward pass that runs the transformer blocks, used for features and entropy profiles
Everything else (fine-tuning, Hindcast, feature baselines) is written once against this interface.
"""
import torch
import torch.nn as nn


class Adapter:
    name = "adapter"
    family = "other"
    native_horizon = 64
    max_context = None

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.module: nn.Module = None

    # ---------------- to implement ----------------
    def loss(self, ctx, fut):
        raise NotImplementedError

    @torch.no_grad()
    def forecast_once(self, ctx, h):
        """Point forecast of at most native_horizon steps."""
        raise NotImplementedError

    @torch.no_grad()
    def encode(self, ctx):
        """Run the blocks once (output ignored); hooks collect the layer outputs."""
        raise NotImplementedError

    # ---------------- shared ----------------
    def train_horizon(self, H):
        return min(H, self.native_horizon)

    def trim(self, ctx):
        if self.max_context and ctx.shape[-1] > self.max_context:
            return ctx[..., -self.max_context:]
        return ctx

    @torch.no_grad()
    def forecast(self, ctx, H, micro=32):
        """Point forecast of H steps; contexts are extended with the model's own forecast beyond native_horizon."""
        outs = []
        for i in range(0, len(ctx), micro):
            c = ctx[i:i + micro].to(self.device, torch.float32)
            pieces, done = [], 0
            while done < H:
                h = min(self.native_horizon, H - done)
                f = self.forecast_once(self.trim(c), h).float()[:, :h]
                pieces.append(f)
                c = torch.cat([c, f], dim=-1)
                done += h
            outs.append(torch.cat(pieces, dim=-1).cpu())
        return torch.cat(outs)

    def params(self):
        return [p for p in self.module.parameters() if p.requires_grad]

    def n_params(self):
        return sum(p.numel() for p in self.module.parameters())

    @torch.no_grad()
    def snapshot(self):
        return [p.detach().clone() for p in self.params()]

    @torch.no_grad()
    def restore(self, snap):
        for p, s in zip(self.params(), snap):
            p.copy_(s)

    @torch.no_grad()
    def move(self, snap, direction, s):
        """Set parameters to theta_0 - s * d."""
        for p, p0, d in zip(self.params(), snap, direction):
            p.copy_(p0 - s * d)

    def blocks(self):
        if getattr(self, "_blocks", None) is None:
            self._blocks = find_blocks(self.module)
        return self._blocks

    @torch.no_grad()
    def layer_outputs(self, ctx, mode="mean", max_tokens=10000, micro=32, seed=0):
        """Outputs of every block. mode 'mean': token-averaged [B, d] per block. mode 'tokens': a random subset of at
        most max_tokens token embeddings [n, d] per block, pooled over all windows (for the entropy profile)."""
        blocks, store, handles, seen = self.blocks(), {}, [], set()
        gen = torch.Generator().manual_seed(seed)
        per_batch = max(1, max_tokens // max(1, (len(ctx) + micro - 1) // micro))

        def hook(i):
            def f(_m, _inp, out):
                if i in seen: return
                seen.add(i)
                o = out[0] if isinstance(out, (tuple, list)) else out
                if hasattr(o, "last_hidden_state"): o = o.last_hidden_state
                if not torch.is_tensor(o): return
                o = o.detach().float()
                if o.dim() == 2: o = o[:, None]
                if o.dim() > 3: o = o.flatten(1, -2)
                if mode == "mean":
                    store.setdefault(i, []).append(o.mean(1).cpu())
                else:
                    tok = o.reshape(-1, o.shape[-1]).cpu()
                    k = min(per_batch, len(tok))
                    store.setdefault(i, []).append(tok[torch.randperm(len(tok), generator=gen)[:k]])
            return f

        for i, b in enumerate(blocks):
            handles.append(b.register_forward_hook(hook(i)))
        try:
            for j in range(0, len(ctx), micro):
                seen.clear()
                self.encode(self.trim(ctx[j:j + micro].to(self.device, torch.float32)))
        finally:
            for h in handles: h.remove()
        return [torch.cat(store[i]) for i in range(len(blocks)) if i in store]

    def tokens(self, x):
        """Differentiable output of the last block, [B, T, d] (Benchmark B puts a new head on it)."""
        blk, box = self.blocks()[-1], {}

        def f(_m, _i, out):
            if "o" not in box:
                o = out[0] if isinstance(out, (tuple, list)) else out
                box["o"] = o.last_hidden_state if hasattr(o, "last_hidden_state") else o
        enc = type(self).encode
        enc = getattr(enc, "__wrapped__", enc)
        h = blk.register_forward_hook(f)
        try:
            enc(self, self.trim(x.to(self.device, torch.float32)))
        finally:
            h.remove()
        o = box["o"].float()
        return o if o.dim() == 3 else o[:, None]

    @torch.no_grad()
    def features(self, ctx):
        """Mean-pooled outputs of the first and the last block, [B, d] each."""
        layers = self.layer_outputs(ctx, mode="mean")
        return layers[0], layers[-1]


def find_blocks(module):
    """The repeated transformer blocks of a model, in order: every nn.ModuleList of >= 2 modules of the same class that
    is not nested inside another such list (encoder and decoder lists are both kept, MoE experts are not)."""
    cands = []
    for name, m in module.named_modules():
        if isinstance(m, nn.ModuleList) and len(m) >= 2 and len({type(c) for c in m}) == 1:
            cands.append((name, m))
    top = [(n, m) for n, m in cands if not any(n != o and n.startswith(o + ".") for o, _ in cands)]
    blocks = []
    for _, m in top:
        blocks += list(m)
    if not blocks:
        raise RuntimeError("no repeated blocks found; override Adapter.blocks()")
    return blocks

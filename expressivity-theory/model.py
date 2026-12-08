"""Small hookable decoder-only transformer for algorithmic tasks.

Hooks: pass `hooks={name: fn}` to forward; fn(tensor) -> tensor (or None to keep).
Hook names:
  resid_pre{l}   residual stream entering block l           [B,T,d]
  attn_out{l}    attention output (after W_O) of block l    [B,T,d]
  head_out{l}    per-head outputs before summing            [B,H,T,d]
  attn_pat{l}    attention probabilities                    [B,H,T,T]
  mlp_post{l}    MLP hidden activations                     [B,T,d_mlp]
  mlp_out{l}     MLP output                                 [B,T,d]
  resid_final    residual entering unembedding              [B,T,d]
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_cache(T, dh, base=10000.0, device="cpu"):
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device).float() / dh))
    t = torch.arange(T, device=device).float()
    f = torch.outer(t, inv)  # [T, dh/2]
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x [B,H,T,dh]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack([o1, o2], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, H, d_mlp, ln=True, mlp=True):
        super().__init__()
        self.H, self.dh = H, d // H
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.use_mlp = mlp
        if mlp:
            self.fc1 = nn.Linear(d, d_mlp)
            self.fc2 = nn.Linear(d_mlp, d)
        self.ln1 = nn.LayerNorm(d) if ln else nn.Identity()
        self.ln2 = nn.LayerNorm(d) if ln else nn.Identity()

    def forward(self, x, l, hooks, rope, causal):
        B, T, d = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(B, T, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        if rope is not None:
            cos, sin = rope
            q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        if causal:
            m = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            s = s.masked_fill(m, float("-inf"))
        p = s.softmax(-1)
        p = _hook(hooks, f"attn_pat{l}", p)
        z = p @ v  # [B,H,T,dh]
        Wo = self.o.weight.view(d, self.H, self.dh)  # [d, H, dh]
        ho = torch.einsum("bhtk,dhk->bhtd", z, Wo)
        ho = _hook(hooks, f"head_out{l}", ho)
        a = _hook(hooks, f"attn_out{l}", ho.sum(1))
        x = x + a
        if self.use_mlp:
            u = F.relu(self.fc1(self.ln2(x)))
            u = _hook(hooks, f"mlp_post{l}", u)
            mo = _hook(hooks, f"mlp_out{l}", self.fc2(u))
            x = x + mo
        return x


def _hook(hooks, name, t):
    if hooks and name in hooks:
        r = hooks[name](t)
        if r is not None:
            return r
    return t


class Transformer(nn.Module):
    def __init__(self, vocab, n_out, d=128, L=2, H=4, d_mlp=512, max_T=256,
                 pos="rope", ln=True, causal=True, mlp=True):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = pos
        if pos == "learned":
            self.pe = nn.Parameter(torch.randn(max_T, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, H, d_mlp, ln, mlp) for _ in range(L)])
        self.lnf = nn.LayerNorm(d) if ln else nn.Identity()
        self.unemb = nn.Linear(d, n_out, bias=False)
        self.causal = causal
        self.max_T = max_T
        self.H = H
        if pos == "rope":
            cos, sin = rope_cache(max_T, d // H)
            self.register_buffer("rcos", cos, persistent=False)
            self.register_buffer("rsin", sin, persistent=False)

    def forward(self, idx, hooks=None, offset=0):
        B, T = idx.shape
        x = self.emb(idx)
        if self.pos == "learned":
            x = x + self.pe[offset:offset + T]
        rope = None
        if self.pos == "rope":
            if T > self.rcos.shape[0]:
                cos, sin = rope_cache(T, self.blocks[0].dh, device=idx.device)
                self.rcos, self.rsin = cos, sin
            rope = (self.rcos, self.rsin)
        for l, b in enumerate(self.blocks):
            x = _hook(hooks, f"resid_pre{l}", x)
            x = b(x, l, hooks, rope, self.causal)
        x = _hook(hooks, "resid_final", x)
        return self.unemb(self.lnf(x))


def cache_hooks(names):
    """Return (hooks, store) that record activations for given names."""
    store = {}
    def mk(n):
        def f(t):
            store[n] = t.detach()
        return f
    return {n: mk(n) for n in names}, store

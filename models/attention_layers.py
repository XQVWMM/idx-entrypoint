"""Blok yang dipakai bersama oleh baseline dan ST-GAT (Bab 3.3-3.4). Bentuk data: [hari B, look-back L, saham N, d]."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class GatedResidual(nn.Module):
    """GRN: dua lapis dense (ELU), gated linear unit, residual, lalu layer norm."""

    def __init__(self, d, dropout, out=None):
        super().__init__()
        out = out or d
        self.body = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.Linear(d, d), nn.Dropout(dropout), nn.Linear(d, 2 * out), nn.GLU())
        self.skip = nn.Identity() if out == d else nn.Linear(d, out)
        self.norm = nn.LayerNorm(out)

    def forward(self, x):
        return self.norm(self.skip(x) + self.body(x))


class VariableSelection(nn.Module):
    """Proyeksi per fitur, GRN per fitur, lalu bobot softmax antar-fitur."""

    def __init__(self, features, d, dropout):
        super().__init__()
        self.scale = nn.Parameter(torch.randn(features, d) / math.sqrt(d))
        self.shift = nn.Parameter(torch.zeros(features, d))
        self.each = nn.ModuleList(GatedResidual(d, dropout) for _ in range(features))
        self.weights = nn.Sequential(nn.Linear(features * d, d), GatedResidual(d, dropout, features), nn.Softmax(-1))

    def forward(self, x):
        z = x[..., None] * self.scale + self.shift
        w = self.weights(z.flatten(-2))
        return (torch.stack([grn(z[..., i, :]) for i, grn in enumerate(self.each)], -2) * w[..., None]).sum(-2)


class GraphAttention(nn.Module):
    """GATv2 multi-head (pers. 6-7) pada tetangga hari yang sama ditambah self-loop; indeks -1 berarti tidak ada tetangga."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads = heads
        self.target, self.source = nn.Linear(d, d), nn.Linear(d, d)
        self.value = nn.Linear(d, d, bias=False)
        self.score = nn.Parameter(torch.empty(heads, d // heads))
        nn.init.xavier_uniform_(self.score)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, neighbors):
        B, L, N, d = h.shape
        own = torch.arange(N, device=h.device).view(1, 1, N, 1).expand(B, L, N, 1)
        index = torch.cat([own, neighbors], -1)
        split = lambda z: z.unflatten(-1, (self.heads, -1))
        at = index.clamp(min=0).flatten(2)[..., None].expand(-1, -1, -1, d)
        peers = lambda z: split(z.gather(2, at).view(B, L, N, -1, d))
        e = (F.leaky_relu(split(self.target(h))[:, :, :, None] + peers(self.source(h)), 0.2) * self.score).sum(-1)
        a = self.dropout(e.masked_fill(index[..., None] < 0, -torch.inf).softmax(3))
        return F.elu((a[..., None] * peers(self.value(h))).sum(3)).flatten(-2)


class SelfAttention(nn.Module):
    """Scaled dot-product multi-head pada sumbu kedua dari belakang; mask True = boleh dilihat."""

    def __init__(self, d, heads, dropout, shared_value=False):
        super().__init__()
        self.heads, self.shared_value = heads, shared_value
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.v = nn.Linear(d, d // heads if shared_value else d)
        self.out = nn.Linear(d // heads if shared_value else d, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        split = lambda z: z.unflatten(-1, (self.heads, -1)).transpose(-3, -2)
        q, k = split(self.q(x)), split(self.k(x))
        score = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        if mask is not None:
            score = score.masked_fill(~mask, -torch.inf)
        a = self.dropout(score.softmax(-1))
        if self.shared_value:
            return self.out(a.mean(-3) @ self.v(x))
        return self.out((a @ split(self.v(x))).transpose(-3, -2).flatten(-2))


class EncoderLayer(nn.Module):
    """Lapis Transformer pre-norm: self-attention lalu feed-forward."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attention = SelfAttention(d, heads, dropout)
        self.feed = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.dropout(self.attention(self.norm1(x), mask))
        return x + self.dropout(self.feed(self.norm2(x)))


def causal_mask(length, device):
    return torch.ones(length, length, dtype=torch.bool, device=device).tril()


def positional_encoding(length, d, device):
    t = torch.arange(length, device=device)[:, None]
    f = torch.exp(torch.arange(0, d, 2, device=device) * (-math.log(10000.0) / d))
    return torch.stack([torch.sin(t * f), torch.cos(t * f)], -1).flatten(1)

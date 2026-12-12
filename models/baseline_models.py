"""Baseline Tabel 4.2. Semua model: forward(x [B,L,N,F], neighbors [B,L,N,k], active [B,L,N]) -> logit [B,N,3], urutan kelas -1, 0, +1."""
import torch
from torch import nn

from models.attention_layers import (EncoderLayer, GatedResidual, GraphAttention, SelfAttention, VariableSelection, causal_mask,
                                     positional_encoding)


class LSTMClassifier(nn.Module):
    def __init__(self, features, c):
        super().__init__()
        d = c["hidden"]
        self.encoder = nn.LSTM(features, d, c["blocks"], batch_first=True, dropout=c["dropout"] if c["blocks"] > 1 else 0)
        self.head = nn.Sequential(nn.Dropout(c["dropout"]), nn.Linear(d, 3))

    def forward(self, x, neighbors, active):
        B, L, N, _ = x.shape
        h, _ = self.encoder(x.transpose(1, 2).flatten(0, 1))
        return self.head(h[:, -1]).view(B, N, 3)


class TransformerClassifier(nn.Module):
    def __init__(self, features, c):
        super().__init__()
        d = c["hidden"]
        self.project = nn.Linear(features, d)
        self.layers = nn.ModuleList(EncoderLayer(d, c["heads"], c["dropout"]) for _ in range(c["blocks"]))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))

    def forward(self, x, neighbors, active):
        h = self.project(x).transpose(1, 2)
        h = h + positional_encoding(h.shape[2], h.shape[3], h.device)
        for layer in self.layers:
            h = layer(h, causal_mask(h.shape[2], h.device))
        return self.head(h[:, :, -1])


class TFTClassifier(nn.Module):
    """Temporal Fusion Transformer tanpa decoder multi-horizon: variable selection, LSTM, attention dengan value bersama, GRN."""

    def __init__(self, features, c):
        super().__init__()
        d, p = c["hidden"], c["dropout"]
        gate = lambda: nn.Sequential(nn.Dropout(p), nn.Linear(d, 2 * d), nn.GLU())
        self.select = VariableSelection(features, d, p)
        self.encoder = nn.LSTM(d, d, batch_first=True)
        self.gate_lstm, self.norm_lstm = gate(), nn.LayerNorm(d)
        self.enrich = GatedResidual(d, p)
        self.attention = SelfAttention(d, c["heads"], p, shared_value=True)
        self.gate_attention, self.norm_attention = gate(), nn.LayerNorm(d)
        self.feed = GatedResidual(d, p)
        self.gate_out, self.norm_out = gate(), nn.LayerNorm(d)
        self.head = nn.Linear(d, 3)

    def forward(self, x, neighbors, active):
        B, L, N, _ = x.shape
        z = self.select(x).transpose(1, 2).flatten(0, 1)
        local = self.norm_lstm(z + self.gate_lstm(self.encoder(z)[0]))
        h = self.enrich(local)
        h = self.norm_attention(h + self.gate_attention(self.attention(h, causal_mask(L, x.device))))
        h = self.norm_out(local + self.gate_out(self.feed(h)))
        return self.head(h[:, -1]).view(B, N, 3)


class GATLSTMClassifier(nn.Module):
    def __init__(self, features, c):
        super().__init__()
        d = c["hidden"]
        self.project = nn.Linear(features, d)
        self.graph = GraphAttention(d, c["heads"], c["dropout"])
        self.norm = nn.LayerNorm(d)
        self.temporal = LSTMClassifier(d, c)

    def forward(self, x, neighbors, active):
        h = self.project(x)
        return self.temporal(self.norm(h + self.graph(h, neighbors)), neighbors, active)


class MASTERClassifier(nn.Module):
    """MASTER: gate fitur dari rata-rata pasar, attention antar-hari, attention antar-saham, lalu agregasi ke hari terakhir."""

    def __init__(self, features, c):
        super().__init__()
        d = c["hidden"]
        self.gate = nn.Linear(features, features)
        self.project = nn.Linear(features, d)
        self.intra = EncoderLayer(d, c["heads"], c["dropout"])
        self.inter = EncoderLayer(d, c["heads"], c["dropout"])
        self.query = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, 3)

    def forward(self, x, neighbors, active):
        B, L, N, F = x.shape
        live = active[:, -1, :, None].float()
        market = (x[:, -1] * live).sum(1) / live.sum(1).clamp(min=1)
        h = self.project(x * F * self.gate(market).softmax(-1)[:, None, None])
        h = h + positional_encoding(L, h.shape[-1], x.device)[:, None]
        h = self.intra(h.transpose(1, 2)).transpose(1, 2)
        visible = active[:, :, None, None] | torch.eye(N, dtype=torch.bool, device=x.device)
        h = self.inter(h, visible).transpose(1, 2)
        weight = (self.query(h) @ h[:, :, -1, :, None]).softmax(2)
        return self.head((weight * h).sum(2))


BASELINES = dict(lstm=LSTMClassifier, transformer=TransformerClassifier, tft=TFTClassifier, gat_lstm=GATLSTMClassifier, master=MASTERClassifier)

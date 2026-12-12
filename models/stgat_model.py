"""ST-GAT (Bab 3.3-3.4, pers. 5-8) dan varian ablation Tabel 4.3. Antarmuka sama dengan models/baseline_models.py."""
from functools import partial

from torch import nn

from models.attention_layers import GatedResidual, GraphAttention, SelfAttention, VariableSelection, causal_mask, positional_encoding


def feed_forward(d, dropout):
    return nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.Dropout(dropout), nn.Linear(d, d))


class STGATBlock(nn.Module):
    """Pers. (8): graph attention per hari, attention kausal per saham, GRN, residual, layer norm."""

    def __init__(self, d, heads, dropout, graph, gating):
        super().__init__()
        self.spatial = GraphAttention(d, heads, dropout) if graph else None
        self.temporal = SelfAttention(d, heads, dropout)
        self.feed = GatedResidual(d, dropout) if gating else feed_forward(d, dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, z, neighbors):
        h = self.spatial(z, neighbors) if self.spatial is not None else z
        h = self.temporal(h.transpose(1, 2), causal_mask(z.shape[1], z.device)).transpose(1, 2)
        return self.norm(z + self.feed(h))


class STGATClassifier(nn.Module):
    def __init__(self, features, c, graph=True, gating=True):
        super().__init__()
        d = c["hidden"]
        self.embed = VariableSelection(features, d, c["dropout"]) if gating else nn.Linear(features, d)
        self.blocks = nn.ModuleList(STGATBlock(d, c["heads"], c["dropout"], graph, gating) for _ in range(c["blocks"]))
        self.head = nn.Linear(d, 3)

    def forward(self, x, neighbors, active):
        z = self.embed(x)
        z = z + positional_encoding(z.shape[1], z.shape[-1], z.device)[:, None]
        for block in self.blocks:
            z = block(z, neighbors)
        return self.head(z[:, -1])


STGAT = dict(stgat=STGATClassifier, stgat_raw_labels=STGATClassifier, stgat_no_graph=partial(STGATClassifier, graph=False),
             stgat_no_gating=partial(STGATClassifier, gating=False), stgat_static_graph=STGATClassifier, stgat_basic_features=STGATClassifier)
DATA_VARIANT = dict(stgat_raw_labels=dict(train_labels="raw"), stgat_static_graph=dict(static_graph=True), stgat_basic_features=dict(feature_set="basic"))

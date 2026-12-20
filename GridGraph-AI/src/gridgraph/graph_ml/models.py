"""Graph neural networks for observation-level (graph-level) classification.

Graph  = the grid: nodes = substations, edges = IN-SERVICE power lines (both directions).
Label  = system-level (game over within H steps), hence a graph-classification readout
         (mean || max pooling over substations) -- NOT an arbitrary node-level label.
"""
from __future__ import annotations
import gridgraph.compat  # noqa: F401  (must precede torch_geometric)
import torch, torch.nn as nn
from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool, global_max_pool


class GridGNN(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 48, layers: int = 3, arch: str = "graphsage", heads: int = 2,
                 dropout: float = 0.2, n_global: int = 0):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        mk = (lambda: SAGEConv(hidden, hidden)) if arch == "graphsage" else (lambda: GATConv(hidden, hidden // heads, heads=heads, add_self_loops=True))
        if arch not in ("graphsage", "gat"): raise ValueError(arch)
        self.convs = nn.ModuleList([mk() for _ in range(layers)]); self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden + n_global, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.n_global = n_global

    def forward(self, x, edge_index, batch, size: int, g=None):
        h = torch.relu(self.inp(x))
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.drop(torch.relu(norm(conv(h, edge_index))))     # residual message passing
        z = torch.cat([global_mean_pool(h, batch, size=size), global_max_pool(h, batch, size=size)] + ([g] if self.n_global else []), dim=1)
        return self.head(z).squeeze(-1)

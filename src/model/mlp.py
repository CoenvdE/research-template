"""Example network: a plain nn.Module, no training logic (that lives in src/train/module.py).

Replace it with the real network; keep the training wiring in src/train/module.py.
"""

from torch import nn


class MLP(nn.Sequential):
    """Three linear layers with SiLU in between: in_dim -> hidden_dim -> hidden_dim -> out_dim."""

    def __init__(self, in_dim: int = 8, hidden_dim: int = 64, out_dim: int = 4):
        super().__init__(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

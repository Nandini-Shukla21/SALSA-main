import torch
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
    """LLaMA-style gated feed-forward projection."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = x.chunk(2, dim=-1)
        return x * F.silu(gate)


class FeedForward(nn.Module):
    """Configurable FFN with SwiGLU, GELU, or ReLU activation."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0, activation: str = "swiglu"):
        super().__init__()
        activation = activation.lower()
        self.activation_name = activation
        if activation == "swiglu":
            self.w1 = nn.Linear(dim, 2 * hidden_dim)
            self.act = SwiGLU()
        elif activation == "gelu":
            self.w1 = nn.Linear(dim, hidden_dim)
            self.act = nn.GELU()
        elif activation == "relu":
            self.w1 = nn.Linear(dim, hidden_dim)
            self.act = nn.ReLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        self.w2 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(self.act(self.w1(x))))

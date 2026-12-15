"""Common neural network components shared by encoders and decoders."""
import torch
from torch import nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root mean square layer normalisation."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x)
        return output * self.weight


class RMSSetNorm(nn.Module):
    """Mask-aware RMS normalisation layer for sets."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, 1, dim))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        input_dtype = x.dtype

        if attn_mask is None:
            mean_sq = x.pow(2).mean(dim=(1, 2), keepdim=True)
        else:
            mask_expanded = attn_mask.unsqueeze(-1)
            sum_sq = (x.pow(2) * mask_expanded).sum(dim=(1, 2), keepdim=True)
            n_elements = (attn_mask.sum(dim=1, keepdim=True) * x.shape[-1]).clamp(min=1).unsqueeze(-1)
            mean_sq = sum_sq / n_elements

        rms = torch.sqrt(mean_sq + self.eps)
        x_norm = x / rms
        return (x_norm * self.gamma).to(input_dtype)


class FeedForward(nn.Module):
    """Standard feed-forward network with GELU activation."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        hidden_dim = hidden_dim or 4 * dim
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.gelu(self.w1(x))))

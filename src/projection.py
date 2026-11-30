"""Shared complex-to-real projections for learnable polyphase sampling.

PolyDec implements Eq. (13) of Gabot et al., WACV 2026.
Inputs: complex logits (..., P), typically (B, 4).
Outputs: real logits with the same shape. One mapping is shared across phases.
"""

import torch
from torch import nn


class NormProjection(nn.Module):
    """Parameter-free magnitude projection (LPS Norm, not APS)."""

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(z):
            raise TypeError("Expected complex-valued logits")
        return z.abs()


class PolyDec(nn.Module):
    """Polynomial in Re(z) and Im(z), including all orders 1..degree."""

    def __init__(self, degree: int = 2):
        super().__init__()
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
            raise ValueError("degree must be a positive integer")
        self.degree = degree
        # Degree 1: a, b; degree 2 adds a^2, ab, b^2; etc.
        self.powers = tuple(
            (i, m - i)
            for m in range(1, degree + 1)
            for i in range(m, -1, -1)
        )
        self.projection = nn.Linear(len(self.powers), 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(z):
            raise TypeError("Expected complex-valued logits")
        a, b = z.real, z.imag
        features = torch.stack(
            [(a ** i) * (b ** j) for i, j in self.powers], dim=-1
        )
        # Same scalar map at every position; no phase-specific weights.
        # Match the module dtype (complex64 inputs normally use float32).
        features = features.to(dtype=self.projection.weight.dtype)
        return self.projection(features).squeeze(-1)


def build_projection(name: str = "polydec", degree: int = 2) -> nn.Module:
    """Construct the projection selected by a training configuration."""
    name = name.lower()
    if name == "norm":
        return NormProjection()
    if name == "polydec":
        return PolyDec(degree)
    raise ValueError(f"Unknown projection: {name!r}. Use 'norm' or 'polydec'.")

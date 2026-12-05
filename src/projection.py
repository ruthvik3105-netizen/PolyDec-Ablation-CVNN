"""Shared complex-to-real projections for learnable polyphase sampling.

Implements Norm, PolyDec (Eq. 13), and MLP (Eq. 14) of Gabot et al. (WACV 2026),
together with ChebyPolyDec: a bounded tensor-product Chebyshev polynomial basis
applied to radially compressed complex logits.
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
    """Unnormalized monomial polynomial in Re(z) and Im(z), orders 1..degree."""

    def __init__(self, degree: int = 2):
        super().__init__()
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
            raise ValueError("degree must be a positive integer")
        self.degree = degree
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
        features = features.to(dtype=self.projection.weight.dtype)
        return self.projection(features).squeeze(-1)


class ChebyPolyDec(nn.Module):
    """Bounded tensor-product Chebyshev complex-to-real polynomial projection.

    1) Smooth radial compression: r = sqrt(Re(z)^2 + Im(z)^2 + 1e-12),
       z_tilde = (tanh(r) / r) * z, preserving phase for nonzero inputs while
       mapping coordinates into (-1, 1)^2.
    2) Tensor-product Chebyshev basis T_i(a_tilde) * T_j(b_tilde) in [-1, 1]
       (orthogonal on [-1, 1]^2 under the Chebyshev product weight, not on the
       unit disk or empirical SAR distribution). Matches raw PolyDec's parameter
       count at the same degree; learned linear weights remain unconstrained.
    """

    def __init__(self, degree: int = 2):
        super().__init__()
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
            raise ValueError("degree must be a positive integer")
        self.degree = degree
        self.powers = tuple(
            (i, m - i)
            for m in range(1, degree + 1)
            for i in range(m, -1, -1)
        )
        self.projection = nn.Linear(len(self.powers), 1)

    @staticmethod
    def _chebyshev_table(u: torch.Tensor, max_deg: int) -> list[torch.Tensor]:
        table = [torch.ones_like(u)]
        if max_deg >= 1:
            table.append(u)
        for _ in range(2, max_deg + 1):
            table.append(2.0 * u * table[-1] - table[-2])
        return table

    def basis_features(self, z: torch.Tensor) -> torch.Tensor:
        r = torch.sqrt(z.real.square() + z.imag.square() + 1e-12)
        scale = torch.tanh(r) / r
        a = z.real * scale
        b = z.imag * scale
        Ta = self._chebyshev_table(a, self.degree)
        Tb = self._chebyshev_table(b, self.degree)
        return torch.stack([Ta[i] * Tb[j] for i, j in self.powers], dim=-1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(z):
            raise TypeError("Expected complex-valued logits")
        features = self.basis_features(z).to(dtype=self.projection.weight.dtype)
        return self.projection(features).squeeze(-1)


class MLPProjection(nn.Module):
    """Shared real-valued 2-layer MLP on [Re(z), Im(z)] (Gabot et al., Eq. 14)."""

    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        if not isinstance(hidden_dim, int) or isinstance(hidden_dim, bool) or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(z):
            raise TypeError("Expected complex-valued logits")
        features = torch.stack((z.real, z.imag), dim=-1)
        features = features.to(dtype=self.net[0].weight.dtype)
        return self.net(features).squeeze(-1)


def build_projection(name: str = "polydec", degree: int = 2, mlp_hidden: int = 16) -> nn.Module:
    """Construct the projection selected by a training configuration."""
    name = name.lower()
    if name == "norm":
        return NormProjection()
    if name == "polydec":
        return PolyDec(degree)
    if name == "cheby":
        return ChebyPolyDec(degree)
    if name == "mlp":
        return MLPProjection(mlp_hidden)
    raise ValueError(f"Unknown projection: {name!r}. Use 'norm', 'polydec', 'cheby', or 'mlp'.")

"""2-Stage Symmetric Complex & Real Autoencoders for Real PolSAR Benchmarks.

Implements Gabot et al. (WACV 2026) building blocks:
  - ModReLU (Type B phase-preserving complex activation, Eq. 7) vs SplitReLU (Type A)
  - CircularLPF2d (2D binomial anti-aliasing filter for LPF baseline & post-IPoly analysis)
  - APS (Adaptive Polyphase Sampling, Chaman & Dokmanic 2021)
  - LPS with Norm, PolyDec (degrees 1..M), and MLP projections (Eq. 13 & 14)
  - Non-equivariant baselines (Fixed-grid Strided, BlurPool LPF)
  - Parameter-matched Dual-RVNN with real-valued LPS
"""
import torch
from torch import nn
from torch.nn import functional as F

from .projection import ChebyPolyDec, MLPProjection, PolyDec, build_projection
from .sampling import ComplexConv2d, PolyphaseUpsample, polyphase_components

ALL_VARIANTS = (
    "strided",
    "lpf",
    "dual_rvnn",
    "aps",
    "norm",
    "d1",
    "d2",
    "d3",
    "d4",
    "d6",
    "mlp",
    "d2_splitrelu",
    "d2_postlpf",
    "cheby_d2",
    "cheby_d3",
    "cheby_d4",
    "cheby_d6",
)


class ModReLU(nn.Module):
    """Phase-preserving Type B complex activation: ReLU(|z| + b) * z / |z| (Eq. 7)."""

    def __init__(self, channels: int, init_bias: float = 0.0):
        super().__init__()
        self.bias = nn.Parameter(torch.full((1, channels, 1, 1), init_bias))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(z):
            raise TypeError("ModReLU expects a complex tensor")
        # Smooth magnitude avoids NaN Wirtinger gradients at z == 0
        mag = torch.sqrt(z.real.square() + z.imag.square() + 1e-12)
        scale = F.relu(mag + self.bias) / mag
        return torch.complex(z.real * scale, z.imag * scale)


class SplitReLU(nn.Module):
    """Type A complex activation applying ReLU independently to Re(z) and Im(z)."""

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(z):
            raise TypeError("SplitReLU expects a complex tensor")
        return torch.complex(F.relu(z.real), F.relu(z.imag))


def _make_activation(kind: str, channels: int) -> nn.Module:
    kind = kind.lower()
    if kind == "modrelu":
        return ModReLU(channels)
    if kind == "splitrelu":
        return SplitReLU()
    raise ValueError(f"Unknown activation: {kind!r}")


class CircularLPF2d(nn.Module):
    """Fixed separable 2D binomial low-pass filter [1,2,1]^T[1,2,1]/16 with circular padding."""

    def __init__(self, channels: int, scale: float = 1.0):
        super().__init__()
        self.channels = channels
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = torch.outer(k1d, k1d)
        k2d = (k2d / k2d.sum()) * float(scale)
        self.register_buffer("weight", k2d.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))

    def _filter_real(self, x: torch.Tensor) -> torch.Tensor:
        x_pad = F.pad(x, (1, 1, 1, 1), mode="circular")
        return F.conv2d(x_pad, self.weight.to(dtype=x.dtype), groups=self.channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_complex(x):
            return torch.complex(self._filter_real(x.real), self._filter_real(x.imag))
        return self._filter_real(x)


class PhaseScorer2d(nn.Module):
    """Shared shift-invariant complex CNN + global mean pool across 4 polyphase components."""

    def __init__(self, channels: int, scorer_channels: int = 8, activation: str = "modrelu"):
        super().__init__()
        self.conv = ComplexConv2d(channels, scorer_channels, kernel_size=3)
        self.act = _make_activation(activation, scorer_channels)
        self.out = ComplexConv2d(scorer_channels, 1, kernel_size=1)

    def forward(self, phases: torch.Tensor) -> torch.Tensor:
        b, p, c, h, w = phases.shape
        z = self.out(self.act(self.conv(phases.reshape(b * p, c, h, w))))
        return z.mean(dim=(-1, -2)).reshape(b, p)


class PolyphaseDownsample2d(nn.Module):
    """Shift-equivariant complex downsampling supporting APS and LPS (Norm / PolyDec / MLP)."""

    def __init__(
        self,
        channels: int,
        projection: str = "polydec",
        degree: int = 2,
        tau: float = 1.0,
        scorer_channels: int = 8,
        activation: str = "modrelu",
        mlp_hidden: int = 16,
    ):
        super().__init__()
        if tau <= 0:
            raise ValueError("tau must be positive")
        self.projection_name = projection.lower()
        self.tau = float(tau)
        if self.projection_name == "aps":
            self.scorer = None
            self.projection = None
        else:
            self.scorer = PhaseScorer2d(channels, scorer_channels, activation=activation)
            self.projection = build_projection(self.projection_name, degree=degree, mlp_hidden=mlp_hidden)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phases = polyphase_components(x)  # (B, 4, C, H/2, W/2)
        if self.projection_name == "aps":
            # APS: deterministic argmax of global L2 norm per polyphase component
            norms = torch.linalg.vector_norm(phases.flatten(2), dim=2)  # (B, 4)
            weights = F.one_hot(norms.argmax(dim=1), num_classes=4).to(x.real.dtype)
        else:
            logits = self.scorer(phases)
            scores = self.projection(logits)
            if self.training:
                weights = F.gumbel_softmax(scores, tau=self.tau, hard=True, dim=1)
            else:
                weights = F.one_hot(scores.argmax(dim=1), num_classes=4).to(scores.dtype)
        selected = (phases * weights[:, :, None, None, None]).sum(dim=1)
        return selected, weights


class EquivariantComplexAE(nn.Module):
    """2-stage symmetric shift-equivariant complex autoencoder (Claim 3 compliant)."""

    def __init__(
        self,
        in_channels: int = 6,
        base_channels: int = 16,
        projection: str = "polydec",
        degree: int = 2,
        activation: str = "modrelu",
        post_lpf: bool = False,
        tau: float = 1.0,
        scorer_channels: int = 8,
        mlp_hidden: int = 16,
    ):
        super().__init__()
        c1, c2 = base_channels, base_channels * 2
        self.enc1 = ComplexConv2d(in_channels, c1, kernel_size=3)
        self.act_e1 = _make_activation(activation, c1)
        self.down1 = PolyphaseDownsample2d(
            c1, projection=projection, degree=degree, tau=tau,
            scorer_channels=scorer_channels, activation=activation, mlp_hidden=mlp_hidden,
        )
        self.enc2 = ComplexConv2d(c1, c2, kernel_size=3)
        self.act_e2 = _make_activation(activation, c2)
        self.down2 = PolyphaseDownsample2d(
            c2, projection=projection, degree=degree, tau=tau,
            scorer_channels=scorer_channels, activation=activation, mlp_hidden=mlp_hidden,
        )
        self.bot = ComplexConv2d(c2, c2, kernel_size=3)
        self.act_b = _make_activation(activation, c2)

        self.up2 = PolyphaseUpsample()
        self.lpf2 = CircularLPF2d(c2, scale=4.0) if post_lpf else nn.Identity()
        self.dec2 = ComplexConv2d(c2, c1, kernel_size=3)
        self.act_d2 = _make_activation(activation, c1)

        self.up1 = PolyphaseUpsample()
        self.lpf1 = CircularLPF2d(c1, scale=4.0) if post_lpf else nn.Identity()
        self.dec1 = ComplexConv2d(c1, in_channels, kernel_size=3)

    def set_tau(self, tau: float) -> None:
        self.down1.tau = float(tau)
        self.down2.tau = float(tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act_e1(self.enc1(x))
        x, w1 = self.down1(x)
        x = self.act_e2(self.enc2(x))
        x, w2 = self.down2(x)
        x = self.act_b(self.bot(x))
        x = self.lpf2(self.up2(x, w2))
        x = self.act_d2(self.dec2(x))
        x = self.lpf1(self.up1(x, w1))
        return self.dec1(x)


class FixedGridComplexAE(nn.Module):
    """Non-equivariant 2-stage CVNN baseline: fixed-grid D_2 downsampling, optional LPF (Zhang 2019)."""

    def __init__(
        self,
        in_channels: int = 6,
        base_channels: int = 16,
        use_lpf: bool = False,
        activation: str = "modrelu",
    ):
        super().__init__()
        c1, c2 = base_channels, base_channels * 2
        self.enc1 = ComplexConv2d(in_channels, c1, kernel_size=3)
        self.act_e1 = _make_activation(activation, c1)
        self.pre_lpf1 = CircularLPF2d(c1, scale=1.0) if use_lpf else nn.Identity()

        self.enc2 = ComplexConv2d(c1, c2, kernel_size=3)
        self.act_e2 = _make_activation(activation, c2)
        self.pre_lpf2 = CircularLPF2d(c2, scale=1.0) if use_lpf else nn.Identity()

        self.bot = ComplexConv2d(c2, c2, kernel_size=3)
        self.act_b = _make_activation(activation, c2)

        self.post_lpf2 = CircularLPF2d(c2, scale=4.0) if use_lpf else nn.Identity()
        self.dec2 = ComplexConv2d(c2, c1, kernel_size=3)
        self.act_d2 = _make_activation(activation, c1)

        self.post_lpf1 = CircularLPF2d(c1, scale=4.0) if use_lpf else nn.Identity()
        self.dec1 = ComplexConv2d(c1, in_channels, kernel_size=3)

    @staticmethod
    def _fixed_upsample(x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        out = torch.zeros((b, c, 2 * h, 2 * w), dtype=x.dtype, device=x.device)
        out[..., ::2, ::2] = x
        return out

    def set_tau(self, tau: float) -> None:
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act_e1(self.enc1(x))
        x = self.pre_lpf1(x)[..., ::2, ::2]
        x = self.act_e2(self.enc2(x))
        x = self.pre_lpf2(x)[..., ::2, ::2]
        x = self.act_b(self.bot(x))
        x = self.post_lpf2(self._fixed_upsample(x))
        x = self.act_d2(self.dec2(x))
        x = self.post_lpf1(self._fixed_upsample(x))
        return self.dec1(x)


class _RealCircularConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        self.pad = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad:
            x = F.pad(x, (self.pad,) * 4, mode="circular")
        return self.conv(x)


class _RealPolyphaseDownsample(nn.Module):
    def __init__(self, channels: int, scorer_channels: int = 12, tau: float = 1.0):
        super().__init__()
        self.tau = float(tau)
        self.conv = _RealCircularConv2d(channels, scorer_channels, kernel_size=3)
        self.out = _RealCircularConv2d(scorer_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phases = polyphase_components(x)
        b, p, c, h, w = phases.shape
        scores = self.out(F.relu(self.conv(phases.reshape(b * p, c, h, w)))).mean(dim=(-1, -2)).reshape(b, p)
        if self.training:
            weights = F.gumbel_softmax(scores, tau=self.tau, hard=True, dim=1)
        else:
            weights = F.one_hot(scores.argmax(dim=1), num_classes=4).to(scores.dtype)
        selected = (phases * weights[:, :, None, None, None]).sum(dim=1)
        return selected, weights


class DualRVNN_LPS_AE(nn.Module):
    """Parameter-matched real-valued Dual-RVNN with 2-stage LPS (Gabot et al. Sec. 2)."""

    def __init__(self, in_channels: int = 6, base_channels: int = 22, tau: float = 1.0):
        super().__init__()
        r_in = in_channels * 2
        c1, c2 = base_channels, base_channels * 2
        self.enc1 = _RealCircularConv2d(r_in, c1, 3)
        self.down1 = _RealPolyphaseDownsample(c1, scorer_channels=11, tau=tau)
        self.enc2 = _RealCircularConv2d(c1, c2, 3)
        self.down2 = _RealPolyphaseDownsample(c2, scorer_channels=11, tau=tau)
        self.bot = _RealCircularConv2d(c2, c2, 3)
        self.up2 = PolyphaseUpsample()
        self.dec2 = _RealCircularConv2d(c2, c1, 3)
        self.up1 = PolyphaseUpsample()
        self.dec1 = _RealCircularConv2d(c1, r_in, 3)

    def set_tau(self, tau: float) -> None:
        self.down1.tau = float(tau)
        self.down2.tau = float(tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(x):
            raise TypeError("DualRVNN_LPS_AE expects a complex tensor and stacks Re/Im internally")
        r = torch.cat((x.real, x.imag), dim=1)
        r = F.relu(self.enc1(r))
        r, w1 = self.down1(r)
        r = F.relu(self.enc2(r))
        r, w2 = self.down2(r)
        r = F.relu(self.bot(r))
        r = self.up2(r, w2)
        r = F.relu(self.dec2(r))
        r = self.up1(r, w1)
        out = self.dec1(r)
        yr, yi = out.chunk(2, dim=1)
        return torch.complex(yr, yi)


def build_benchmark_model(
    variant: str,
    in_channels: int = 6,
    base_channels: int = 16,
    tau: float = 1.0,
) -> nn.Module:
    """Factory for all 13 controlled PolSAR benchmark variants."""
    v = variant.lower()
    if v == "strided":
        return FixedGridComplexAE(in_channels, base_channels, use_lpf=False, activation="modrelu")
    if v == "lpf":
        return FixedGridComplexAE(in_channels, base_channels, use_lpf=True, activation="modrelu")
    if v == "dual_rvnn":
        # sqrt(2) * base_channels matches real trainable parameter count of full CVNN
        rvnn_base = int(round(base_channels * (2 ** 0.5)))
        return DualRVNN_LPS_AE(in_channels, base_channels=rvnn_base, tau=tau)
    if v == "aps":
        return EquivariantComplexAE(in_channels, base_channels, projection="aps", activation="modrelu", tau=tau)
    if v == "norm":
        return EquivariantComplexAE(in_channels, base_channels, projection="norm", activation="modrelu", tau=tau)
    if v == "mlp":
        return EquivariantComplexAE(in_channels, base_channels, projection="mlp", activation="modrelu", tau=tau)
    if v == "d2_splitrelu":
        return EquivariantComplexAE(in_channels, base_channels, projection="polydec", degree=2, activation="splitrelu", tau=tau)
    if v == "d2_postlpf":
        return EquivariantComplexAE(in_channels, base_channels, projection="polydec", degree=2, activation="modrelu", post_lpf=True, tau=tau)
    if v.startswith("cheby_d") and v[7:].isdigit() and int(v[7:]) >= 1:
        return EquivariantComplexAE(in_channels, base_channels, projection="cheby", degree=int(v[7:]), activation="modrelu", tau=tau)
    if v.startswith("d") and v[1:].isdigit() and int(v[1:]) >= 1:
        return EquivariantComplexAE(in_channels, base_channels, projection="polydec", degree=int(v[1:]), activation="modrelu", tau=tau)
    raise ValueError(f"Unknown benchmark variant: {variant!r}")


def count_model_params(model: nn.Module) -> tuple[int, int]:
    """Return (total_real_params, projection_real_params)."""
    total = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters() if p.requires_grad)
    proj = 0
    for m in model.modules():
        if isinstance(m, (PolyDec, ChebyPolyDec, MLPProjection)):
            proj += sum(p.numel() for p in m.parameters() if p.requires_grad)
    return total, proj


"""Circular polyphase sampling with a shared learnable complex scorer."""
import torch
from torch import nn
from torch.nn import functional as F
from .projection import build_projection


class ComplexConv2d(nn.Module):
    """Stride-one complex convolution, implemented by a packed real convolution."""
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError('kernel_size must be odd')
        self.padding = kernel_size // 2
        self.real = nn.Conv2d(in_channels, out_channels, kernel_size, bias=False)
        self.imag = nn.Conv2d(in_channels, out_channels, kernel_size, bias=False)
        self.bias_real = nn.Parameter(torch.zeros(out_channels))
        self.bias_imag = nn.Parameter(torch.zeros(out_channels))
        with torch.no_grad():
            self.real.weight.mul_(2**-0.5)
            self.imag.weight.mul_(2**-0.5)

    def forward(self, x):
        if not torch.is_complex(x):
            raise TypeError('Expected complex tensor')
        xr, xi = x.real, x.imag
        wr, wi = self.real.weight, self.imag.weight
        packed = torch.cat((xr, xi), dim=1)
        kernel = torch.cat((torch.cat((wr, -wi), 1), torch.cat((wi, wr), 1)), 0)
        if self.padding:
            packed = F.pad(packed, (self.padding,)*4, mode='circular')
        y = F.conv2d(packed, kernel, torch.cat((self.bias_real, self.bias_imag)))
        yr, yi = y.chunk(2, dim=1)
        return torch.complex(yr, yi)


def complex_relu(x):
    return torch.complex(F.relu(x.real), F.relu(x.imag))


def polyphase_components(x):
    """(B,C,H,W) -> (B,4,C,H/2,W/2), order (00,01,10,11)."""
    if x.ndim != 4 or x.shape[-2] % 2 or x.shape[-1] % 2:
        raise ValueError('Expected 4-D input with even spatial dimensions')
    return torch.stack([x[..., r::2, c::2] for r in range(2) for c in range(2)], dim=1)


class PhaseScorer(nn.Module):
    """One shared circular stride-one CNN and global pooling per phase."""
    def __init__(self, channels, scorer_channels=4):
        super().__init__()
        self.conv = ComplexConv2d(channels, scorer_channels)
        self.out = ComplexConv2d(scorer_channels, 1, kernel_size=1)

    def forward(self, phases):
        b, p, c, h, w = phases.shape
        z = self.out(complex_relu(self.conv(phases.reshape(b*p, c, h, w))))
        return z.mean(dim=(-1,-2)).reshape(b, p)


class PolyphaseDownsample(nn.Module):
    def __init__(self, channels, projection='polydec', degree=2, tau=1.0, scorer_channels=4):
        super().__init__()
        if tau <= 0:
            raise ValueError('tau must be positive')
        self.tau = tau
        self.scorer = PhaseScorer(channels, scorer_channels)
        self.projection = build_projection(projection, degree)

    def forward(self, x):
        phases = polyphase_components(x)
        scores = self.projection(self.scorer(phases))
        if self.training:
            weights = F.gumbel_softmax(scores, tau=self.tau, hard=True, dim=1)
        else:
            weights = F.one_hot(scores.argmax(dim=1), num_classes=4).to(scores.dtype)
        # Do not replace with argmax/gather during training: it cuts score gradients.
        selected = (phases * weights[:, :, None, None, None]).sum(dim=1)
        return selected, weights


class PolyphaseUpsample(nn.Module):
    """Reinsert selected coarse features at the corresponding original parity."""
    def forward(self, x, weights):
        b,c,h,w = x.shape
        if weights.shape != (b,4):
            raise ValueError('weights must have shape (B,4)')
        phases = x[:, None] * weights[:, :, None, None, None]
        # Inverse of polyphase decomposition: interleave row/column parity.
        return phases.reshape(b,2,2,c,h,w).permute(0,3,4,1,5,2).reshape(b,c,2*h,2*w)

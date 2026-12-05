"""Verification suite for 2-stage PolSAR architectures, MLPProjection, ModReLU & H-alpha."""
import numpy as np
import pytest
import torch

from src.metrics import shift_error
from src.polsar_data import classification_oa_f1, cloude_pottier_h_alpha, compress_t3, decompress_t3
from src.polsar_models import ALL_VARIANTS, ModReLU, build_benchmark_model, count_model_params
from src.projection import MLPProjection, build_projection


def _dummy_complex_batch(b=2, c=6, h=32, w=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn((b, c, h, w), generator=g), torch.randn((b, c, h, w), generator=g))


def test_modrelu_preserves_phase_and_finite_grad_at_zero():
    act = ModReLU(channels=4, init_bias=0.1)
    z = torch.complex(torch.tensor([[[[0.0, 1.0, -2.0]]]], dtype=torch.float32),
                      torch.tensor([[[[0.0, 1.5, 0.5]]]], dtype=torch.float32)).repeat(1, 4, 1, 1)
    z.requires_grad_(True)
    y = act(z)
    # Non-zero active elements preserve exact phase
    nz = z.abs() > 1e-6
    phase_diff = torch.angle(y[nz] * z[nz].conj()).abs().max().item()
    assert phase_diff < 1e-5
    y.abs().square().sum().backward()
    assert torch.isfinite(z.grad.abs()).all()
    assert torch.isfinite(act.bias.grad).all()


def test_mlp_projection_permutation_equivariance():
    proj = build_projection("mlp", mlp_hidden=16)
    assert isinstance(proj, MLPProjection)
    g = torch.Generator().manual_seed(7)
    z = torch.complex(torch.randn((4, 4), generator=g), torch.randn((4, 4), generator=g))
    perm = torch.tensor([2, 0, 3, 1])
    out = proj(z)
    out_perm = proj(z[:, perm])
    assert out.shape == (4, 4) and not torch.is_complex(out)
    assert torch.allclose(out_perm, out[:, perm], atol=1e-6)


@pytest.mark.parametrize("variant", [v for v in ALL_VARIANTS if v not in ("strided", "lpf")])
def test_equivariant_variants_achieve_exact_shift_equivariance(variant):
    torch.manual_seed(123)
    model = build_benchmark_model(variant, in_channels=6, base_channels=8).eval()
    x = _dummy_complex_batch(b=2, c=6, h=32, w=32, seed=5)
    mean_err, max_err = shift_error(model, x, shifts=((1, 0), (0, 1), (1, 1), (3, 5), (2, 4)))
    assert max_err < 1e-5, f"{variant} broke shift equivariance: max_err={max_err}"


@pytest.mark.parametrize("variant", ["strided", "lpf"])
def test_non_equivariant_baselines_break_shift_equivariance(variant):
    torch.manual_seed(123)
    model = build_benchmark_model(variant, in_channels=6, base_channels=8).eval()
    x = _dummy_complex_batch(b=2, c=6, h=32, w=32, seed=5)
    mean_err, max_err = shift_error(model, x, shifts=((1, 0), (0, 1), (1, 1)))
    assert mean_err > 1e-2, f"{variant} should be non-equivariant, got mean_err={mean_err}"


@pytest.mark.parametrize("variant", ALL_VARIANTS)
def test_all_variants_forward_backward_finite(variant):
    torch.manual_seed(0)
    model = build_benchmark_model(variant, in_channels=6, base_channels=8).train()
    x = _dummy_complex_batch(b=2, c=6, h=32, w=32, seed=1)
    y = model(x)
    assert y.shape == x.shape and torch.is_complex(y) and y.abs().mean().item() > 1e-4
    loss = (y - x).abs().square().mean()
    loss.backward()
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad.abs()).all()


def test_polsar_compression_and_h_alpha_invariants():
    rng = np.random.default_rng(42)
    # Construct valid PSD 3x3 Hermitian matrices via A A^H
    A = rng.normal(size=(16, 16, 3, 3)) + 1j * rng.normal(size=(16, 16, 3, 3))
    T = np.matmul(A, np.conj(np.swapaxes(A, -1, -2))) * 0.1
    t6 = np.stack([T[..., 0, 0], T[..., 1, 1], T[..., 2, 2], T[..., 0, 1], T[..., 0, 2], T[..., 1, 2]], axis=0).astype(np.complex64)
    comp = compress_t3(t6, scale=0.1, rms=0.8)
    rec = decompress_t3(comp, scale=0.1, rms=0.8)
    assert np.allclose(rec, t6, rtol=1e-4, atol=1e-5)
    H, alpha, zones = cloude_pottier_h_alpha(rec)
    assert H.min() >= 0.0 and H.max() <= 1.0
    assert alpha.min() >= 0.0 and alpha.max() <= 90.0
    oa, f1 = classification_oa_f1(zones, zones)
    assert oa == 100.0 and f1 == 100.0



def test_cheby_polydec_bounded_permutation_and_param_match():
    from src.projection import ChebyPolyDec, PolyDec
    for deg in (2, 3, 4, 6):
        c = ChebyPolyDec(deg)
        p = PolyDec(deg)
        assert sum(x.numel() for x in c.parameters()) == sum(x.numel() for x in p.parameters())
        # Extreme magnitude logits |z| ~ 100 must remain strictly bounded in [-1, 1]
        z_big = torch.complex(torch.tensor([[100.0, -50.0, 0.0, 25.0]]), torch.tensor([[-80.0, 60.0, 0.0, -30.0]]))
        feats = c.basis_features(z_big)
        assert torch.isfinite(feats).all() and feats.abs().max().item() <= 1.0 + 1e-5
        # Permutation equivariance
        perm = torch.tensor([3, 1, 0, 2])
        assert torch.allclose(c(z_big[:, perm]), c(z_big)[:, perm], atol=1e-6)
        # Finite gradient at z = 0
        z0 = torch.complex(torch.zeros((2, 4)), torch.zeros((2, 4))).requires_grad_(True)
        c(z0).sum().backward()
        assert torch.isfinite(z0.grad.abs()).all()

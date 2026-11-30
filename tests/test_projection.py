import pytest
import torch
import torch.nn.functional as F

from src.projection import NormProjection, PolyDec, build_projection


@pytest.mark.parametrize('degree', range(1, 7))
def test_shape_and_parameter_count(degree):
    p = PolyDec(degree)
    z = torch.randn(8, 4, dtype=torch.complex64)
    y = p(z)
    assert y.shape == z.shape
    assert not torch.is_complex(y)
    assert sum(w.numel() for w in p.parameters()) == (degree + 1) * (degree + 2) // 2
    assert torch.isfinite(y).all()


def test_quadratic_formula():
    p = PolyDec(2)
    assert p.powers == ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
    with torch.no_grad():
        p.projection.weight.copy_(torch.tensor([[1., 2., 3., 4., 5.]]))
        p.projection.bias.fill_(0.5)
    z = torch.tensor([[2+3j, -1+2j, 0j, 1-1j]])
    a, b = z.real, z.imag
    expected = .5 + a + 2*b + 3*a*a + 4*a*b + 5*b*b
    torch.testing.assert_close(p(z), expected)


@pytest.mark.parametrize('degree', range(1, 7))
def test_permutation_equivariance(degree):
    p = PolyDec(degree)
    z = torch.randn(6, 4, dtype=torch.complex64)
    perm = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(p(z[:, perm]), p(z)[:, perm])


@pytest.mark.parametrize('degree', range(1, 7))
def test_straight_through_gradient(degree):
    torch.manual_seed(42)
    p = PolyDec(degree)
    z = torch.randn(8, 4, dtype=torch.complex64, requires_grad=True)
    scores = p(z)
    selection = F.gumbel_softmax(scores, tau=1., hard=True, dim=-1)
    torch.testing.assert_close(selection.sum(-1), torch.ones(8))
    assert ((selection == 0) | (selection == 1)).all()
    # Distinct candidate costs ensure a nonconstant selection objective.
    loss = (selection * torch.arange(4.)).sum()
    loss.backward()
    for grad in (p.projection.weight.grad, z.grad):
        assert grad is not None and torch.isfinite(grad).all()
        assert grad.abs().sum() > 0
    # A shared bias cancels in softmax (up to floating point error).
    torch.testing.assert_close(p.projection.bias.grad, torch.zeros(1), atol=1e-5, rtol=0)


def test_norm_and_factory():
    z = torch.tensor([[3+4j, 0j, -1j, -2+0j]])
    p = build_projection('norm')
    assert isinstance(p, NormProjection)
    torch.testing.assert_close(p(z), torch.tensor([[5., 0., 1., 2.]]))
    assert sum(w.numel() for w in p.parameters()) == 0
    assert build_projection('PolyDec', 3).degree == 3
    with pytest.raises(ValueError):
        build_projection('unknown')


@pytest.mark.parametrize('degree', [0, -1, 1.5, True])
def test_invalid_degree(degree):
    with pytest.raises(ValueError):
        PolyDec(degree)


def test_real_input_rejected():
    for p in (PolyDec(2), NormProjection()):
        with pytest.raises(TypeError):
            p(torch.ones(2, 4))

import pytest
import torch
from src.sampling import ComplexConv2d, polyphase_components, PhaseScorer, PolyphaseDownsample, PolyphaseUpsample
from src.model import ComplexAutoencoder
from src.projection import PolyDec


@pytest.fixture(scope='module', autouse=True)
def small_cpu_threadpool():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_complex_convolution():
    torch.manual_seed(4)
    layer = ComplexConv2d(2,3)
    x = torch.randn(2,2,8,10,dtype=torch.complex64)
    r,i = [torch.nn.functional.pad(v,(1,1,1,1),mode='circular') for v in (x.real,x.imag)]
    expected = torch.complex(layer.real(r)-layer.imag(i)+layer.bias_real[None,:,None,None], layer.real(i)+layer.imag(r)+layer.bias_imag[None,:,None,None])
    torch.testing.assert_close(layer(x),expected)


def test_phase_order_and_matching_upsample():
    x = torch.arange(24).reshape(1,1,4,6).to(torch.complex64)
    p = polyphase_components(x)
    assert p.shape == (1,4,1,2,3)
    for k in range(4):
        r,c = divmod(k,2)
        torch.testing.assert_close(p[:,k],x[...,r::2,c::2])
        w = torch.eye(4)[k:k+1]
        actual = PolyphaseUpsample()(p[:,k],w)
        expected = torch.zeros_like(x)
        expected[...,r::2,c::2] = x[...,r::2,c::2]
        torch.testing.assert_close(actual,expected)


def test_odd_shape_rejected():
    with pytest.raises(ValueError):
        polyphase_components(torch.zeros(1,1,5,6))


def test_scorer_shift_permutation():
    torch.manual_seed(11)
    x = torch.randn(2,2,12,16,dtype=torch.complex64)
    scorer = PhaseScorer(2)
    a = scorer(polyphase_components(x))
    for dy,dx in [(1,0),(0,1),(3,-5),(2,4)]:
        b = scorer(polyphase_components(torch.roll(x,(dy,dx),(-2,-1))))
        perm = [2*((r-dy)%2)+(c-dx)%2 for r in range(2) for c in range(2)]
        torch.testing.assert_close(b,a[:,perm],atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize('name,degree',[('norm',2)]+[('polydec',d) for d in range(1,7)])
def test_autoencoder_equivariance(name,degree):
    torch.manual_seed(31)
    m = ComplexAutoencoder(hidden_channels=4,projection=name,degree=degree).eval()
    x = torch.randn(3,1,16,20,dtype=torch.complex64)
    with torch.no_grad():
        y = m(x)
        assert y.shape == x.shape and y.is_complex()
        for shift in [(1,0),(0,1),(1,1),(2,4),(-3,5),(15,19)]:
            shifted = m(torch.roll(x,shift,(-2,-1)))
            torch.testing.assert_close(shifted,torch.roll(y,shift,(-2,-1)),atol=2e-6,rtol=2e-5)


@pytest.mark.parametrize('name,degree',[('norm',2),('polydec',1),('polydec',4),('polydec',6)])
def test_training_gradients(name,degree):
    torch.manual_seed(23)
    m = ComplexAutoencoder(hidden_channels=4,projection=name,degree=degree).train()
    x = torch.randn(4,1,16,16,dtype=torch.complex64)
    y = m(x)
    loss = (y-x).abs().square().mean()
    loss.backward()
    for layer in (m.encoder,m.down.scorer,m.bottleneck,m.decoder):
        grads = [p.grad for p in layer.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads)>0
    if isinstance(m.down.projection,PolyDec):
        g = m.down.projection.projection.weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum()>0


def test_training_weights_and_eval_determinism():
    torch.manual_seed(9)
    down = PolyphaseDownsample(2)
    x = torch.randn(4,2,12,12,dtype=torch.complex64)
    selected, weights = down(x)
    torch.testing.assert_close(weights.sum(1),torch.ones(4))
    assert torch.all((weights == 0) | (weights == 1))
    assert weights.requires_grad
    down.eval()
    a,wa = down(x)
    b,wb = down(x)
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(wa,wb)


def test_exact_ties_are_a_known_limitation():
    # A fixed-index tie break cannot be equivariant under phase permutations.
    torch.manual_seed(7)
    m = ComplexAutoencoder(hidden_channels=4, projection='polydec').eval()
    with torch.no_grad():
        m.down.projection.projection.weight.zero_()
        m.down.projection.projection.bias.zero_()
        x = torch.randn(1,1,16,16,dtype=torch.complex64)
        y = m(x)
        y_shift = m(torch.roll(x,(1,0),(-2,-1)))
        assert not torch.allclose(y_shift,torch.roll(y,(1,0),(-2,-1)))

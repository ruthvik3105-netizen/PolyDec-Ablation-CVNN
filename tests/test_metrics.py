import pytest
import torch
from torch import nn

from src.dataset import get_splits,load_image_splits
from src.metrics import add_noise,complex_mse,count_params,dataset_mse,shift_error
from src.stand_in_model import ComplexAutoencoder
from src.utils import load_shared_initialization


class Scale(nn.Module):
    def __init__(self,mask=False):
        super().__init__()
        self.w=nn.Parameter(torch.ones(1,dtype=torch.complex64))
        self.mask=mask

    def forward(self,x):
        y=x*self.w
        if self.mask:
            y=y*torch.arange(x.shape[-1])
        return y


def test_complex_mse():
    a=torch.tensor([3+4j,0j])
    b=torch.zeros(2,dtype=torch.complex64)
    assert complex_mse(a,b).item()==12.5
    with pytest.raises(ValueError):
        complex_mse(a,b[:1])
    with pytest.raises(ValueError):
        complex_mse(torch.empty(0,dtype=torch.complex64),torch.empty(0,dtype=torch.complex64))
    with pytest.raises(ValueError):
        complex_mse(torch.ones(2),torch.ones(2))


def test_dataset_mse_rejects_empty_shapes_and_invalid_batches():
    x=torch.ones(2,dtype=torch.complex64)
    with pytest.raises(ValueError):
        dataset_mse(Scale(),x,torch.ones(1,dtype=torch.complex64))
    with pytest.raises(ValueError):
        dataset_mse(Scale(),x,batch=0)
    with pytest.raises(ValueError):
        dataset_mse(Scale(),x[:0])


def test_dataset_mse_restores_training_mode_after_model_error():
    class Broken(nn.Module):
        def __init__(self):
            super().__init__()
            self.w=nn.Parameter(torch.ones(1))

        def forward(self,x):
            raise RuntimeError("expected test failure")

    model=Broken().train()
    with pytest.raises(RuntimeError):
        dataset_mse(model,torch.ones(2,1))
    assert model.training


def test_dataset_mse_uneven_batches():
    x=get_splits(n_train=1,n_val=1,n_test=5)[2]
    target=torch.zeros_like(x)
    ans=dataset_mse(Scale(),x,target,batch=2)
    assert ans==pytest.approx(complex_mse(x,target).item(),rel=1e-5)


def test_shift_error_detects_equivariance():
    x=get_splits(n_train=1,n_val=1,n_test=4)[2]
    assert shift_error(Scale(),x)[1]<1e-6
    assert shift_error(Scale(mask=True),x)[0]>1e-2


@pytest.mark.parametrize("snr",[30,10,0])
def test_noise_level(snr):
    x=get_splits(n_train=1,n_val=1,n_test=64)[2]
    noise=add_noise(x,snr,seed=1)-x
    measured=10*torch.log10(x.abs().square().mean()/noise.abs().square().mean())
    assert measured.item()==pytest.approx(snr,abs=0.1)
    assert torch.equal(add_noise(x,snr,seed=1),add_noise(x,snr,seed=1))


def test_noise_rejects_real_or_nonfinite_inputs():
    with pytest.raises(ValueError):
        add_noise(torch.ones(2,1,4,4),20)
    with pytest.raises(ValueError):
        add_noise(torch.ones(2,1,4,4,dtype=torch.complex64),float("nan"))
    with pytest.raises(ValueError):
        add_noise(torch.zeros(2,1,4,4,dtype=torch.complex64),20)


def test_noise_preserves_complex_dtype_and_device():
    x=torch.ones(2,1,4,4,dtype=torch.complex128)
    noisy=add_noise(x,20,seed=2)
    assert noisy.dtype==x.dtype
    assert noisy.device==x.device


def test_splits_fixed_and_distinct():
    a=get_splits(n_train=8,n_val=4,n_test=4)
    b=get_splits(n_train=8,n_val=4,n_test=4)
    for u,v in zip(a,b):
        assert torch.equal(u,v)
        assert u.dtype==torch.complex64
    assert not torch.equal(a[1],a[2])


def test_synthetic_rejects_odd_image_size():
    with pytest.raises(ValueError):
        get_splits(size=31,n_train=1,n_val=1,n_test=1)


def test_image_splits_do_not_overlap(tmp_path):
    import numpy as np
    col=np.tile(np.arange(1,401),(64,1)).astype(np.complex64)
    np.save(tmp_path/"img.npy",col)
    train,val,test=load_image_splits(tmp_path/"img.npy",32)
    assert train.abs().max()<val.abs().min()
    assert val.abs().max()<test.abs().min()


def test_image_splits_reject_zero_training_power(tmp_path):
    import numpy as np
    np.save(tmp_path/"zero.npy",np.zeros((64,400),dtype=np.complex64))
    with pytest.raises(ValueError,match="nonzero power"):
        load_image_splits(tmp_path/"zero.npy",32)


@pytest.mark.parametrize("degree",[1,2,3,4])
def test_param_count(degree):
    base=count_params(ComplexAutoencoder(projection="norm"))
    total,proj=count_params(ComplexAutoencoder(degree=degree))
    assert base[1]==0
    assert proj==(degree+1)*(degree+2)//2
    assert total-base[0]==proj


def test_complex_parameter_counts_as_two_real_parameters():
    assert count_params(Scale())[0]==2


def test_shared_initialization_only_changes_polydec_state():
    torch.manual_seed(1)
    reference=ComplexAutoencoder(projection="norm")
    torch.manual_seed(2)
    model=ComplexAutoencoder(projection="polydec",degree=4)
    load_shared_initialization(reference,model)
    ref=reference.state_dict()
    result=model.state_dict()
    for key in ref:
        torch.testing.assert_close(result[key],ref[key])


@pytest.mark.parametrize("projection,degree",[("norm",1),("polydec",1),("polydec",4)])
def test_stand_in_equivariance_and_gradients(projection,degree):
    torch.manual_seed(0)
    model=ComplexAutoencoder(projection=projection,degree=degree)
    x=get_splits(n_train=1,n_val=1,n_test=8)[2]
    y=model(x)
    assert y.shape==x.shape and y.dtype==torch.complex64
    complex_mse(y,x).backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad.abs()).all()
    assert shift_error(model,x)[1]<1e-4


def test_stand_in_random_and_fixed_selection():
    torch.manual_seed(1)
    model=ComplexAutoencoder(projection="polydec",degree=2).eval()
    x=get_splits(n_train=1,n_val=1,n_test=8)[2]
    model.selector.selection_mode="fixed"
    model(x)
    fixed=model.selector.last_selection.argmax(dim=-1)
    assert torch.equal(fixed,torch.zeros_like(fixed))
    model.selector.selection_mode="random"
    torch.manual_seed(9)
    model(x)
    first=model.selector.last_selection.clone()
    torch.manual_seed(9)
    model(x)
    assert torch.equal(first,model.selector.last_selection)
    model.selector.selection_mode="learned"

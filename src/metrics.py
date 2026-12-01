"""Reconstruction, equivariance, noise and parameter-count metrics."""
import math

import torch

from src.projection import PolyDec

SHIFTS=((1,0),(0,1),(1,1),(3,5),(2,4),(9,7))


def complex_mse(pred,target):
    """Mean squared magnitude of the complex error."""
    if not torch.is_tensor(pred) or not torch.is_tensor(target):
        raise TypeError("pred and target must be tensors")
    if pred.shape!=target.shape:
        raise ValueError("pred and target must have the same shape")
    if pred.numel()==0 or not torch.is_complex(pred) or not torch.is_complex(target):
        raise ValueError("pred and target must be nonempty complex tensors")
    return (pred-target).abs().square().mean()


@torch.no_grad()
def dataset_mse(model,inputs,targets=None,batch=16):
    """MSE over a whole split, weighted by element count. Eval mode."""
    if targets is None:
        targets=inputs
    if not torch.is_tensor(inputs) or not torch.is_tensor(targets):
        raise TypeError("inputs and targets must be tensors")
    if inputs.shape!=targets.shape or inputs.ndim<1 or inputs.shape[0]==0:
        raise ValueError("inputs and targets must have the same nonempty shape")
    if not isinstance(batch,int) or isinstance(batch,bool) or batch<1:
        raise ValueError("batch must be a positive integer")
    parameter=next(model.parameters(),None)
    device=inputs.device if parameter is None else parameter.device
    mode=model.training
    model.eval()
    try:
        sumy=0.0
        for i in range(0,len(inputs),batch):
            x=inputs[i:i+batch].to(device)
            y=targets[i:i+batch].to(device)
            sumy+=(model(x)-y).abs().square().sum().item()
        return sumy/targets.numel()
    finally:
        model.train(mode)


@torch.no_grad()
def shift_error(model,inputs,shifts=SHIFTS,batch=16):
    """Relative error ||f(Tx)-Tf(x)||/||Tf(x)|| for circular shifts T.
    Returns (mean,max) over all shifts and batches. 0 means equivariant."""
    if not torch.is_tensor(inputs) or inputs.ndim<2 or inputs.shape[0]==0:
        raise ValueError("inputs must be a nonempty tensor batch")
    if not shifts:
        raise ValueError("shifts must not be empty")
    if not isinstance(batch,int) or isinstance(batch,bool) or batch<1:
        raise ValueError("batch must be a positive integer")
    parameter=next(model.parameters(),None)
    device=inputs.device if parameter is None else parameter.device
    mode=model.training
    model.eval()
    try:
        arr=[]
        for i in range(0,len(inputs),batch):
            x=inputs[i:i+batch].to(device)
            y=model(x)
            for s in shifts:
                a=model(torch.roll(x,s,dims=(-2,-1)))
                b=torch.roll(y,s,dims=(-2,-1))
                diff=torch.linalg.vector_norm((a-b).flatten(1),dim=1)
                base=torch.linalg.vector_norm(b.flatten(1),dim=1)
                arr.extend((diff/base.clamp_min(1e-12)).tolist())
        return sum(arr)/len(arr),max(arr)
    finally:
        model.train(mode)


def add_noise(x,snr_db,seed=0):
    """Complex Gaussian noise at the given SNR, using each image's power."""
    if not torch.is_tensor(x) or not torch.is_complex(x) or x.ndim<3:
        raise ValueError("x must be a complex tensor with channel and spatial dimensions")
    if not isinstance(snr_db,(int,float)) or isinstance(snr_db,bool) or not math.isfinite(snr_db):
        raise ValueError("snr_db must be a finite number")
    if not isinstance(seed,int) or isinstance(seed,bool):
        raise ValueError("seed must be an integer")
    try:
        scale=10.0**(-float(snr_db)/20.0)
    except OverflowError as err:
        raise ValueError("snr_db is outside the supported numeric range") from err
    device=x.device
    cpu_x=x.to("cpu")
    gen=torch.Generator().manual_seed(seed)
    power=cpu_x.abs().square().mean(dim=(-3,-2,-1),keepdim=True)
    if not torch.isfinite(power).all() or torch.any(power<=0):
        raise ValueError("Each image must have finite,nonzero power for SNR noise")
    std=(power/2).sqrt()*scale
    re=torch.randn(cpu_x.shape,generator=gen,dtype=cpu_x.real.dtype)
    im=torch.randn(cpu_x.shape,generator=gen,dtype=cpu_x.real.dtype)
    return (cpu_x+std*torch.complex(re,im)).to(device)


def count_params(model):
    """Trainable parameters. A complex weight counts as 2 real numbers."""
    total=0
    for p in model.parameters():
        if p.requires_grad:
            total+=p.numel()*(2 if p.is_complex() else 1)
    proj=0
    for m in model.modules():
        if isinstance(m,PolyDec):
            proj+=sum(p.numel() for p in m.parameters() if p.requires_grad)
    return total,proj

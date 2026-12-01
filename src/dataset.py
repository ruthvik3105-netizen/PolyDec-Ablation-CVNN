"""Complex-valued image datasets. Every item is a complex64 tensor (C,H,W)."""
import math

import numpy as np
import torch


def make_synthetic(n,size=32,channels=1,seed=0,waves=3):
    """Sum of complex sinusoids under Gaussian envelopes, unit mean power."""
    if not isinstance(n,int) or isinstance(n,bool) or n<1:
        raise ValueError("n must be a positive integer")
    if not isinstance(size,int) or isinstance(size,bool) or size<2 or size%2:
        raise ValueError("size must be a positive even integer")
    if not isinstance(channels,int) or isinstance(channels,bool) or channels<1:
        raise ValueError("channels must be a positive integer")
    if not isinstance(waves,int) or isinstance(waves,bool) or waves<1:
        raise ValueError("waves must be a positive integer")
    gen=torch.Generator().manual_seed(seed)
    grid=torch.linspace(0,1,size)
    yy,xx=torch.meshgrid(grid,grid,indexing="ij")
    shape=(n,channels,waves,1,1)
    cx=torch.rand(shape,generator=gen)
    cy=torch.rand(shape,generator=gen)
    sig=0.1+0.25*torch.rand(shape,generator=gen)
    fx=16*torch.rand(shape,generator=gen)-8
    fy=16*torch.rand(shape,generator=gen)-8
    phase=2*math.pi*torch.rand(shape,generator=gen)
    amp=0.5+torch.rand(shape,generator=gen)
    env=amp*torch.exp(-((xx-cx)**2+(yy-cy)**2)/(2*sig**2))
    ang=2*math.pi*(fx*xx+fy*yy)+phase
    arr=torch.polar(env,ang).sum(dim=2)
    power=arr.abs().square().mean(dim=(1,2,3),keepdim=True)
    return arr/power.sqrt()


def cut_patches(img,size):
    """Non-overlapping patches from a (C,H,W) tensor."""
    if img.ndim!=3:
        raise ValueError("img must have shape (C,H,W)")
    if not isinstance(size,int) or isinstance(size,bool) or size<1:
        raise ValueError("size must be a positive integer")
    c,h,w=img.shape
    ans=[]
    for i in range(0,h-size+1,size):
        for j in range(0,w-size+1,size):
            ans.append(img[:,i:i+size,j:j+size])
    if not ans:
        raise ValueError("Image region is smaller than the patch size")
    return torch.stack(ans)


def load_image_splits(path,size=32):
    """Split one large complex .npy image, (H,W) or (C,H,W), into left 70%,
    middle 15% and right 15% so that train/val/test never share pixels."""
    arr=np.load(path,allow_pickle=False)
    if not np.iscomplexobj(arr):
        raise ValueError("Expected a complex-valued array")
    img=torch.from_numpy(arr.astype(np.complex64))
    if img.ndim==2:
        img=img.unsqueeze(0)
    if img.ndim!=3:
        raise ValueError("Expected shape (H,W) or (C,H,W)")
    if not torch.isfinite(img.abs()).all():
        raise ValueError("Data contains NaN or infinite values")
    if not isinstance(size,int) or isinstance(size,bool) or size<2 or size%2:
        raise ValueError("size must be a positive even integer")
    w=img.shape[2]
    a,b=int(0.7*w),int(0.85*w)
    train=cut_patches(img[:,:,:a],size)
    val=cut_patches(img[:,:,a:b],size)
    test=cut_patches(img[:,:,b:],size)
    # one scale, taken from the training region only
    scale=train.abs().square().mean().sqrt()
    if not torch.isfinite(scale) or scale.item()==0:
        raise ValueError("Training region must have finite, nonzero power")
    return train/scale,val/scale,test/scale


def get_splits(path=None,size=32,channels=1,n_train=256,n_val=64,n_test=64,seed=0):
    """Return fixed (train,val,test) tensors. Synthetic if path is None."""
    for count in (n_train,n_val,n_test):
        if not isinstance(count,int) or isinstance(count,bool) or count<1:
            raise ValueError("split sample counts must be positive integers")
    if path:
        return load_image_splits(path,size)
    train=make_synthetic(n_train,size,channels,seed)
    val=make_synthetic(n_val,size,channels,seed+1)
    test=make_synthetic(n_test,size,channels,seed+2)
    return train,val,test

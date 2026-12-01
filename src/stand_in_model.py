"""TEMPORARY stand-in for Member 1's autoencoder (src/model.py).

Same constructor and tensor interface. Used only with --stand_in, and its
results are written to separate stand_in folders.
"""
import torch
import torch.nn.functional as F
from torch import nn

from src.projection import build_projection


def conv(c_in,c_out):
    return nn.Conv2d(c_in,c_out,3,padding=1,padding_mode="circular",dtype=torch.complex64)


class ModReLU(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.bias=nn.Parameter(torch.zeros(1,channels,1,1))

    def forward(self,z):
        mag=z.abs()
        return z*(F.relu(mag+self.bias)/(mag+1e-8))


class PolyphaseSelector(nn.Module):
    """Scores the 4 polyphase components with shared weights."""

    def __init__(self,channels,projection,degree):
        super().__init__()
        self.net=nn.Sequential(conv(channels,channels),ModReLU(channels),conv(channels,1))
        self.score=build_projection(projection,degree)
        self.selection_mode="learned"
        self.last_selection=None

    def forward(self,comps):
        b,p,c,h,w=comps.shape
        logits=self.net(comps.reshape(b*p,c,h,w)).mean(dim=(1,2,3)).reshape(b,p)
        scores=self.score(logits)
        if self.training:
            if self.selection_mode!="learned":
                raise ValueError("random and fixed selection are evaluation-only")
            selected=F.gumbel_softmax(scores,tau=1.0,hard=True,dim=-1)
        elif self.selection_mode=="learned":
            selected=F.one_hot(scores.argmax(dim=-1),p).to(scores.dtype)
        elif self.selection_mode=="fixed":
            indices=torch.zeros(b,dtype=torch.long,device=scores.device)
            selected=F.one_hot(indices,p).to(scores.dtype)
        elif self.selection_mode=="random":
            indices=torch.randint(p,(b,),device=scores.device)
            selected=F.one_hot(indices,p).to(scores.dtype)
        else:
            raise ValueError("selection_mode must be learned,random or fixed")
        self.last_selection=selected.detach()
        return selected


def split_phases(x):
    """(B,C,H,W) -> (B,4,C,H/2,W/2)"""
    arr=[x[:,:,i::2,j::2] for i in range(2) for j in range(2)]
    return torch.stack(arr,dim=1)


def merge_phases(y,sel):
    """Put y back on the selected grid; the other three grids are zero."""
    b,c,h,w=y.shape
    ans=y.new_zeros(b,c,2*h,2*w)
    k=0
    for i in range(2):
        for j in range(2):
            ans[:,:,i::2,j::2]=y*sel[:,k].view(b,1,1,1)
            k+=1
    return ans


class ComplexAutoencoder(nn.Module):
    def __init__(self,in_channels=1,hidden_channels=8,projection="polydec",degree=2):
        super().__init__()
        self.enc=conv(in_channels,hidden_channels)
        self.act1=ModReLU(hidden_channels)
        self.selector=PolyphaseSelector(hidden_channels,projection,degree)
        self.mid=conv(hidden_channels,hidden_channels)
        self.act2=ModReLU(hidden_channels)
        self.dec=conv(hidden_channels,hidden_channels)
        self.act3=ModReLU(hidden_channels)
        self.out=conv(hidden_channels,in_channels)

    def forward(self,x):
        if x.shape[-1]%2 or x.shape[-2]%2:
            raise ValueError("Height and width must be even")
        h=self.act1(self.enc(x))
        comps=split_phases(h)
        sel=self.selector(comps)
        low=(comps*sel[:,:,None,None,None]).sum(dim=1)
        low=self.act2(self.mid(low))
        up=merge_phases(low,sel)
        return self.out(self.act3(self.dec(up)))

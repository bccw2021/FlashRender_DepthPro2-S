"""Causal temporal fusion on RGB-D history. Inputs never contain target imagery."""
import torch
from torch import nn
from safetensors.torch import load_file
from v7_net import block,resize
from v8_common import *


def inject(rgb,mem,extra):
    """Mix a validation-selected 10% observed color only on new history support."""
    out=rgb.copy()
    out[extra]=np.rint(.9*rgb[extra]+.1*mem[extra]).astype('uint8')
    return out


def view(x):
    return x.permute(0,3,1,2).float()/255


class Temporal8(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(40,16,2)
        self.b=block(16,24,2)
        self.c=block(24,36,2)
        self.d=block(36,48,2)
        self.e=block(84,32)
        self.f=block(56,20)
        self.head=nn.Sequential(block(36,16),nn.Conv2d(16,28,1),nn.PixelShuffle(2))

    def forward(self,x,prev):
        base=x[:,:3]
        v7=x[:,3:6]
        rgb=x[:,8:11]
        hist=prev[:,:3]
        m=x[:,11:12]>0
        side=x[:,7:8]>0
        active=(x[:,6:7]>0)&(side|m)
        signals=torch.cat([x,prev,(base-v7).abs(),(base-hist).abs(),
                           (v7-prev[:,3:6]).abs(),(base-rgb).abs()*m],1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.a(signals.contiguous(memory_format=torch.channels_last))
            b=self.b(a)
            c=self.c(b)
            e=self.e(torch.cat([c,resize(self.d(c),c)],1))
            f=self.f(torch.cat([b,resize(e,b)],1))
            out=self.head(torch.cat([a,resize(f,a)],1)).float()
        logits=out[:,:4]+out.new_tensor([1.,0.,-1.,-1.]).view(1,4,1,1)
        available=torch.cat([torch.ones_like(m),side,m,torch.ones_like(m)],1)
        w=logits.masked_fill(~available,-100).softmax(1)
        mix=w[:,:1]*base+w[:,1:2]*v7+w[:,2:3]*rgb+w[:,3:4]*hist
        pred=(mix+.14*out[:,4:].tanh()).clamp(0,1)
        return torch.where(active,pred,base),w*active


def network(name=None):
    net=Temporal8().to('cuda',memory_format=torch.channels_last)
    if name:
        net.load_state_dict(load_file(WEIGHTS/(name+'.safetensors')))
        net.eval().requires_grad_(False)
    return net


def infer(net,arr,prior=None):
    x=view(torch.as_tensor(arr,device='cuda'))
    start=x[:1] if prior is None else view(torch.as_tensor(prior[None],device='cuda'))
    return net(x,torch.cat([start,x[:-1]]))


def dataset(split):
    return [r for r in load('schedule') if r['split']==split]

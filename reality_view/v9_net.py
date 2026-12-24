"""Adapt V8 with two foreground visibility bits in the current and preceding frame."""
import torch
from torch import nn
from safetensors.torch import load_file
from v8_net import Temporal8,view,resize
from v9_common import *


class Temporal9(Temporal8):
    def __init__(self):
        super().__init__()
        self.a[0]=nn.Conv2d(44,16,3,2,1,bias=False)
        self.register_buffer('bias9',torch.tensor([1.,0.,-1.,-1.]).view(1,4,1,1),persistent=False)

    def forward(self,x,prev):
        base=x[:,:3]
        v7=x[:,3:6]
        rgb=x[:,8:11]
        hist=prev[:,:3]
        m=x[:,11:12]>0
        side=x[:,7:8]>0
        active=(x[:,6:7]>0)&(side|m)
        signals=torch.cat([x[:,:14],prev[:,:14],(base-v7).abs(),(base-hist).abs(),
                           (v7-prev[:,3:6]).abs(),(base-rgb).abs()*m,x[:,14:],prev[:,14:]],1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.a(signals.contiguous(memory_format=torch.channels_last))
            b=self.b(a)
            c=self.c(b)
            e=self.e(torch.cat([c,resize(self.d(c),c)],1))
            f=self.f(torch.cat([b,resize(e,b)],1))
            out=self.head(torch.cat([a,resize(f,a)],1)).float()
        logits=out[:,:4]+self.bias9
        available=torch.cat([torch.ones_like(m),side,m,torch.ones_like(m)],1)
        w=logits.masked_fill(~available,-100).softmax(1)
        mix=w[:,:1]*base+w[:,1:2]*v7+w[:,2:3]*rgb+w[:,3:4]*hist
        pred=(mix+.14*out[:,4:].tanh()).clamp(0,1)
        # Preserve V8's additional memory mixture only on static background.
        mix_weight=.1*(m&~side).float()*(1-x[:,14:16].amax(1,keepdim=True))
        pred=pred+mix_weight*(rgb-pred)
        return torch.where(active,pred,base)


def network(train=False):
    net=Temporal9()
    if train:
        state=load_file(V8/'weights/temporal.safetensors')
        w=state['a.0.weight']
        state['a.0.weight']=torch.cat([w,torch.zeros_like(w[:,:4])],1)
    else:state=load_file(WEIGHTS/'motion.safetensors')
    net.load_state_dict(state)
    return net.to('cuda',memory_format=torch.channels_last).train(train).requires_grad_(train)


def source(key):
    if key.startswith('high_'):
        with np.load(V7/'eval'/(key+'.npz')) as a:
            return np.concatenate([a['base'],a['joint'],a['holes'][...,None].astype('uint8')*255,
                                   a['mask'][...,None].astype('uint8')*255],-1)
    return np.load(V8/'data'/(key+'.x.npy'),mmap_mode='r')[...,:8]


def concat_features(a,mem):
    return np.concatenate([a,mem],-1)


def infer(net,x,prev=None):
    q=view(torch.as_tensor(x,device='cuda'))
    start=q[:1] if prev is None else view(torch.as_tensor(prev[None],device='cuda'))
    return net(q,torch.cat([start,q[:-1]]))

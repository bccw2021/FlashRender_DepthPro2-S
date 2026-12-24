"""Soft visibility fusion over calibrated RGB-D projections. No labels at inference."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from v7_common import ROOT

OUT=ROOT/'weights'
STAGES=('sim','real','joint')


def block(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,1,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())


def resize(x,other):
    return F.interpolate(x,size=other.shape[-2:],mode='bilinear',align_corners=False)


def active(x):
    # A real held-out camera uses a stale primary projection. It can be replaced
    # even in covered areas. For high views the current primary mesh is immutable.
    valid=(x[:,11:12]>0)|(x[:,18:19]>0)
    return valid&((x[:,21:22]<.5)|(x[:,4:5]==0))


def simple(x):
    a,b=x[:,11:12],x[:,18:19]
    y=(x[:,7:10]*a+x[:,14:17]*b)/(a+b).clamp_min(1e-6)
    return torch.where(active(x),y,x[:,:3])


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(28,16,2)
        self.b=block(16,24,2)
        self.c=block(24,40,2)
        self.d=block(40,48,2)
        self.e=block(88,32)
        self.f=block(56,20)
        self.head=nn.Sequential(block(36,16),nn.Conv2d(16,24,1),nn.PixelShuffle(2))

    def forward(self,x):
        primary=x[:,:3]
        left=x[:,7:10]
        right=x[:,14:17]
        signals=torch.cat([x,abs(left-primary),abs(right-primary)],1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.a(signals.contiguous(memory_format=torch.channels_last))
            b=self.b(a)
            c=self.c(b)
            e=self.e(torch.cat([c,resize(self.d(c),c)],1))
            f=self.f(torch.cat([b,resize(e,b)],1))
            raw=self.head(torch.cat([a,resize(f,a)],1)).float()
        available=torch.cat([torch.ones_like(x[:,4:5]),x[:,11:12],x[:,18:19]],1)>0
        weights=raw[:,:3].masked_fill(~available,-100).softmax(1)
        rgb=weights[:,:1]*primary+weights[:,1:2]*left+weights[:,2:3]*right
        # Small RGB correction compensates exposure differences between cameras.
        corrected=(rgb+.12*raw[:,3:].tanh()).clamp(0,1)
        return torch.where(active(x),corrected,primary),weights


def network(stage=None):
    model=Fusion().to('cuda',memory_format=torch.channels_last)
    if stage:
        model.load_state_dict(load_file(OUT/(stage+'.safetensors')))
        model.eval().requires_grad_(False)
    return model


def tensor(arr):
    return torch.from_numpy(arr).cuda().permute(0,3,1,2).float()/255


def byte(x):
    return (x.detach().clamp(0,1)*255).round().byte().permute(0,2,3,1).cpu().numpy()


def fetch(rows,field):
    return tensor(np.stack([np.load(ROOT/'pairs'/(r['id']+'_'+field+'.npy')) for r in rows]))


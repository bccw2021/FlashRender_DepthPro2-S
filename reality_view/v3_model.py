"""Student inference. No diffusion, simulator, target, or teacher imports."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
from v3_geometry import prepare, LAGS

ROOT=Path(__file__).resolve().parents[1]/'results/mid_v3'
V2=ROOT.parent/'mid_v2'
INPUT_KEYS=('src','z','uv','z_target','src_pose')


def block(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,1,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.halfres=block(32,24,2)
        self.quarter=block(24,40,2)
        self.eighth=block(40,64,2)
        self.merge4=block(104,40)
        self.merge2=block(64,24)
        self.head=nn.Conv2d(24,9,1)

    def forward(self,c):
        def up(x,skip):
            return torch.cat([F.interpolate(x,size=skip.shape[2:],mode='bilinear',align_corners=False),skip],1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x=self.halfres(c['inputs'].contiguous(memory_format=torch.channels_last))
            y=self.quarter(x)
            d=self.merge4(up(self.eighth(y),y))
            pred=self.head(self.merge2(up(d,x)))
        raw=F.interpolate(pred.float(),size=c['valid'].shape[2:],mode='bilinear',align_corners=False)
        logits=torch.cat((raw[:,:5],raw[:,5:6]+2*c['confidence']-1),1)
        mixture=(c['proposals']*torch.softmax(logits,1)[:,:,None]).sum(1)
        hole=(mixture+.18*raw[:,6:].tanh()).clamp(0,1)
        return torch.where(c['valid'],c['known'],hole)


def model(stage='distill_last'):
    net=Student().to('cuda',memory_format=torch.channels_last)
    net.load_state_dict(load_file(ROOT/'student'/(stage+'.safetensors')))
    return net.eval().requires_grad_(False)


def features(d,k,s=slice(None),mode='full'):
    return prepare(*(d[key][s] for key in INPUT_KEYS),k,mode=mode)


def byte(t):
    return (t.detach().clamp(0,1)*255).round().byte().permute(0,2,3,1).cpu()


@torch.inference_mode()
def infer(net,d,k,mode='full',batch=18):
    # The oldest (t-8) source's risk also depends on the preceding frame.
    out=[]
    for i in range(0,len(d['src']),batch):
        start=max(0,i-max(LAGS)-1)
        c=features(d,k,slice(start,i+batch),mode)
        out.append(byte(net(c)[i-start:]))
    return torch.cat(out)


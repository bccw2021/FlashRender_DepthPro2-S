"""Causal motion estimation. All inputs here are observations or source-derived geometry."""
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
from v3_model import ROOT as V3,block,byte,INPUT_KEYS
from v3_geometry import sample
ROOT=V3.parent/'mid_v4'
OUT=ROOT/'weights'


def load(net,name):
    net.load_state_dict(load_file(OUT/(name+'.safetensors')))
    return net.to('cuda',memory_format=torch.channels_last).eval().requires_grad_(False)


def pair(src,z,pose,k,prev=None):
    # Output resolution always 208x128, so a 480p image does not change the motion prior.
    n,_,h,w=src.shape
    fx,fy,cx,cy=k
    size=(128,208)
    y,x=torch.meshgrid(torch.arange(128,device=z.device),torch.arange(208,device=z.device),indexing='ij')
    x=((x+.5)*(w/208)-cx)/fx
    y=((y+.5)*(h/128)-cy)/fy
    small=F.interpolate(torch.cat([src,z[:,None]],1),size=size,mode='bilinear',align_corners=False)
    concat=lambda a,b:torch.cat([a,b[:-1]],0)
    head,first=(small[:1],pose[:1]) if prev is None else prev
    old=concat(head,small)
    pose0=concat(first,pose)
    rot=pose0[:,:3,:3].transpose(1,2)
    xyz=torch.stack([x*small[:,3],y*small[:,3],small[:,3]],1).flatten(2)
    old_xyz=(rot@pose[:,:3,:3])@xyz + rot@(pose[:,:3,3:]-pose0[:,:3,3:])
    u,v,depth=old_xyz.view(n,3,*size).unbind(1)
    grid=torch.stack([2*(fx*u/depth.clamp_min(.5)+cx)/w-1,2*(fy*v/depth.clamp_min(.5)+cy)/h-1],3)
    aligned=sample(old,grid)
    delta=((aligned[:,3:]-depth[:,None])/depth[:,None].clamp_min(.5)).clamp(-1,1)
    coords=torch.stack([x,y],0)[None].expand(n,-1,-1,-1)
    inp=torch.cat([small[:,:3],(5/small[:,3:]).clamp_max(1),aligned[:,:3],delta,
                  (small[:,:3]-aligned[:,:3])*2,coords],1)
    return inp,(small[-1:].clone(),pose[-1:].clone())


def resize(x,dst):
    return F.interpolate(x,size=dst.shape[-2:],mode='bilinear',align_corners=False)


class Motion(nn.Module):
    """Three semantic logits (other, traffic vehicle, crossing vehicle), X/Z velocity in m/s."""
    def __init__(self):
        super().__init__()
        self.a=block(13,16)
        self.b=block(16,24,2)
        self.c=block(24,40,2)
        self.d=block(40,48,2)
        self.e=block(88,32)
        self.f=block(56,24)
        self.head=nn.Sequential(block(40,16),nn.Conv2d(16,5,1))

    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.a(x.contiguous(memory_format=torch.channels_last))
            b=self.b(a)
            c=self.c(b)
            e=self.e(torch.cat([c,resize(self.d(c),c)],1))
            f=self.f(torch.cat([b,resize(e,b)],1))
            out=self.head(torch.cat([a,resize(f,a)],1)).float()
        return out[:,:3],out[:,3:].tanh()*15


def observations(d,s=slice(None)):
    src=d['src'][s].cuda().permute(0,3,1,2).float()/255
    z=d['z'][s].cuda().float().nan_to_num(1000.).clamp(.1,1000)
    pose=d['src_pose'][s].cuda().float()
    return src,z,pose


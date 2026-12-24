"""Observation-only motion-compensated scene memory and RGB detail network."""
from collections import deque
import ctypes as ct
import torch
from torch import nn
import torch.nn.functional as F
from v4_network import ROOT,block,load,pair,observations,Motion,resize,INPUT_KEYS,byte
from v3_geometry import sample

LAGS=(1,4,8,16,24)
P,I,F32=ct.c_void_p,ct.c_int,ct.c_float
LIB=ct.CDLL(str(ROOT/'geometry.so'))
common=[P,I,I,F32,F32,F32,F32,I]
LIB.project4.argtypes=common+[P]*6+[I,I]
LIB.compose4.argtypes=common+[P]*4+[I]


def launch(func,params,arrays,*extra):
    assert all(a.is_contiguous() and a.is_cuda for a in arrays)
    status=func(*params,*(a.data_ptr() for a in arrays),*extra)
    if status:raise RuntimeError(f'CUDA launch failed: {status}')


class Memory:
    def __init__(self):
        self.prev=None
        self.centroid=None
        self.observed=deque(maxlen=max(LAGS))


def track(prob,velocity,x,pose,state):
    # Estimate the translation of a dominant crossing silhouette from its bearing.
    # Independent longitudinal vehicles still use the local learned velocity.
    py=x[:,12:13]
    inv=x[:,3:4]
    gate=1-((py-.135)*10).clamp(0,1)*((inv-.45)*3).clamp(0,1)
    crossing=prob[:,2:]*gate
    total=crossing.sum((2,3),keepdim=True)
    moment=(crossing*torch.cat([x[:,11:12],inv],1)).sum((2,3),keepdim=True)/total.clamp_min(1)
    centroid=torch.cat([moment,total],1)
    have_prev=state is not None and state.centroid is not None
    first=state.centroid if have_prev else centroid[:1]
    previous=torch.cat([first,centroid[:-1]],0)
    pose0=torch.cat([state.prev[1] if have_prev else pose[:1],pose[:-1]],0)
    rotation=pose[:,:3,:3].transpose(1,2)
    ray=torch.cat([previous[:,0:1,0],torch.zeros_like(previous[:,0:1,0]),torch.ones_like(previous[:,0:1,0])],1)
    ray=rotation@(pose0[:,:3,:3]@ray)
    delta=rotation@(pose[:,:3,3:]-pose0[:,:3,3:])
    depth=(5/moment[:,1:].clamp_min(.25)).clamp(3,15)
    prev_x=(depth+delta[:,2:3,:,None])*ray[:,:1,:,None]/ray[:,2:3,:,None].clamp_min(.5)
    speed=20*(depth*moment[:,:1]-prev_x+delta[:,:1,:,None])
    use=(total>480)&(previous[:,2:]>480)
    lateral=speed.clamp(-12,12)
    weight=use*((crossing-.25)*2).clamp(0,1)
    velocity=velocity*(1-weight)+torch.cat([lateral,torch.zeros_like(lateral)],1)*weight
    if state is not None:state.centroid=centroid[-1:]
    return torch.cat([(1-prob[:,:1])*gate,velocity,crossing],1)


@torch.no_grad()
def prepare(motion,d,k,mode='full',state=None,refine=True):
    """Vectorized for a complete clip, or one new observation with a bounded state."""
    src,z,pose=observations(d)
    pose=pose.contiguous()
    t,_,h,w=src.shape
    assert state is None or t==1
    x,prev=pair(src,z,pose,k,state.prev if state is not None else None)
    logits,v=motion(x)
    prob=logits.softmax(1)
    fields=track(prob,v,x,pose,state) if refine else torch.cat([1-prob[:,:1],v,prob[:,2:]],1)
    dyn=resize(fields,src)
    current=torch.cat([src,z[:,None],dyn],1).permute(0,2,3,1).contiguous()
    uv=d['uv'].cuda().float()
    zt=d['z_target'].cuda().float().contiguous()
    valid=zt.isfinite()&uv.isfinite().all(-1)
    grid=((uv*32).round()/32+.5)*uv.new_tensor([2/w,2/h])-1
    known=(sample(src,grid)*255+.5).floor()/255
    known=torch.where(valid[:,None],known,0)
    mesh=torch.cat([known,torch.where(valid,zt,0.)[:,None]],1).permute(0,2,3,1).contiguous()
    keys=torch.zeros_like(zt,dtype=torch.int64)
    params=(torch.cuda.current_stream().cuda_stream,w,h,*k)
    kind={'full':0,'fixed':1,'blind':2,'single':0,'short':0}[mode]
    for lag in (() if mode=='single' else LAGS[:3] if mode=='short' else LAGS):
        if state is not None:
            if lag>len(state.observed):continue
            past,a=state.observed[-lag]
            offset=0
        else:
            if lag>=t:continue
            past,a=current[:-lag],pose[:-lag]
            offset=lag
        launch(LIB.project4,params+(t-offset,),
               [past,current[offset:],a,pose[offset:],zt[offset:],keys[offset:]],lag,kind)
    if state is not None:
        state.prev=prev
        state.observed.append((current,pose))
    inputs=src.new_empty((t,h,w,48))
    launch(LIB.compose4,params+(t,),[current,mesh,keys,inputs],kind+(4 if refine else 0))
    return dict(inputs=inputs.permute(0,3,1,2),known=known,valid=valid[:,None],
                motion=dyn,age=((keys>>24)&255).byte())


class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(48,32,2)
        self.b=block(32,48,2)
        self.c=block(48,64,2)
        self.d=block(64,80,2)
        self.e=block(144,56)
        self.f=block(104,40)
        self.g=block(72,32)
        self.head=nn.Conv2d(32,44,3,1,1)

    def forward(self,c):
        x=c['inputs']
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.a(x)
            b=self.b(a)
            z=self.c(b)
            e=self.e(torch.cat([z,resize(self.d(z),z)],1))
            f=self.f(torch.cat([b,resize(e,b)],1))
            g=self.g(torch.cat([a,resize(f,a)],1))
            raw=F.pixel_shuffle(self.head(g),2).float()
        weights=raw[:,:8].softmax(1)
        rgb=(x[:,:24].unflatten(1,(8,3))*weights[:,:,None]).sum(1)
        fill=(rgb+.16*torch.tanh(raw[:,8:])).clamp(0,1)
        return torch.where(c['valid'],c['known'],fill)


def models():
    return load(Motion(),'motion'),load(Detail(),'refine')


def inputs(d,s=slice(None)):
    return {k:d[k][s] for k in INPUT_KEYS}


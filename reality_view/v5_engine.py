"""Same source-only observations for offline training, clip tests and sequential replay."""
import ctypes as ct
from functools import cache
import weakref
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
from v4_render import Detail,Memory,load,sample,launch,common,P,I,LAGS,inputs
from v4_network import block,resize,pair,observations,byte,INPUT_KEYS
from v5_motion import ROOT,network

lib=ct.CDLL(str(ROOT/'memory.so'))
lib.project4.argtypes=common+[P]*6+[I,I]
lib.compose4.argtypes=common+[P]*4+[I]
lib.map5.argtypes=common+[P]*6+[I]
lib.fuse5.argtypes=common+[P]*8+[I]


@cache
def tracker_api(training):
    api=ct.CDLL(str(ROOT/('tracks_train.so' if training else 'tracks.so')))
    api.init5.restype=P
    api.init5.argtypes=[]
    api.free5.argtypes=[P]
    api.free5.restype=None
    api.tracks5.argtypes=[P,I]+[ct.c_float]*4+[P]*5
    api.tracks5.restype=None
    return api


class Scene(Memory):
    def __init__(self,training=False):
        super().__init__()
        self.tracker=tracker_api(training)
        self.handle=self.tracker.init5()
        weakref.finalize(self,self.tracker.free5,self.handle)
        self.cells=torch.empty((1<<19,4),device='cuda')
        self.owners=torch.zeros(1<<19,dtype=torch.long,device='cuda')
        self.step=0
        self.last=None
        self.last_pose=None

    def instances(self,prob,v,x,z,poses,k):
        n,h,w=z.shape
        depth=F.interpolate(z[:,None],size=(128,208),mode='bilinear',align_corners=False)
        pack=torch.cat([1-prob[:,:1],v,prob[:,2:],depth,x[:,:3]],1)
        cpu=pack.permute(0,2,3,1).contiguous().cpu().numpy()
        poses=np.ascontiguousarray(poses.cpu().numpy(),dtype='float32')
        velocity=np.zeros((n,128,208,2),'float32')
        ids=np.zeros((n,128,208),'int32')
        rows=np.zeros((n,48,10),'float32')
        fx,fy,cx,cy=k
        self.tracker.tracks5(self.handle,n,fx*208/w,fy*128/h,cx*208/w,cy*128/h,
                        *(a.ctypes.data for a in (cpu,poses,velocity,ids,rows)))
        vec=torch.from_numpy(velocity).cuda().permute(0,3,1,2)
        mask=torch.from_numpy(ids).cuda()[:,None]>0
        presence=torch.where(mask,1-prob[:,:1],(1-prob[:,:1]).clamp_max(.44))
        return torch.cat([presence,vec,torch.minimum(prob[:,2:],presence)],1),ids,rows


class Temporal(nn.Module):
    """Predict convex mixing weights on a half-resolution spatial feature grid."""
    def __init__(self):
        super().__init__()
        self.first=block(24,16,2)
        self.next=block(16,32,2)
        self.deep=block(32,40,2)
        self.merge=block(72,24)
        self.out=nn.Sequential(block(40,16),nn.Conv2d(16,5,1))

    def forward(self,f,valid):
        x=f.permute(0,3,1,2)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=F.interpolate(x,size=(256,416),mode='bilinear',align_corners=False) if x.shape[-1]>416 else x
            a=self.first(y)
            b=self.next(a)
            c=self.merge(torch.cat([resize(self.deep(b),b),b],1))
            logits=self.out(torch.cat([resize(c,a),a],1))
        w=resize(logits.float(),x).softmax(1)
        pred=(f[...,:15].unflatten(-1,(5,3))*w.permute(0,2,3,1)[...,None]).sum(-2)
        return torch.where(valid,x[:,:3],pred.permute(0,3,1,2))


def models(train=False,adapt=True):
    from v4_network import Motion
    motion=network() if adapt else load(Motion(),'motion')
    detail=load(Detail(),'refine')
    temp=Temporal().to('cuda',memory_format=torch.channels_last)
    if not train:
        temp.load_state_dict(load_file(ROOT/'weights/temporal.safetensors'))
        temp.eval().requires_grad_(False)
    return motion,detail,temp


@torch.no_grad()
def candidates(nets,d,k,state=None,mode='full'):
    motion,detail,_=nets
    online=state is not None
    if state is None:state=Scene(training=mode=='training')
    src,z,pose=observations(d)
    t,_,h,w=src.shape
    assert not online or t==1
    pose=pose.contiguous()
    x,prev=pair(src,z,pose,k,state.prev)
    logits,v=motion(x)
    prob=logits.softmax(1)
    fields,ids,rows=state.instances(prob,v,x,z,d['src_pose'],k)
    if mode=='untracked':
        from v4_render import track
        fields=track(prob,v,x,pose,state)
    state.prev=prev
    dyn=resize(fields,src)
    cur=torch.cat([src,z[:,None],dyn],1).permute(0,2,3,1).contiguous()
    uv=d['uv'].cuda().float()
    zt=d['z_target'].cuda().float().contiguous()
    valid=zt.isfinite()&uv.isfinite().all(-1)
    grid=((uv*32).round()/32+.5)*uv.new_tensor([2/w,2/h])-1
    known=(sample(src,grid)*255+.5).floor()/255
    known=torch.where(valid[:,None],known,0.)
    mesh=torch.cat([known,torch.where(valid,zt,0.)[:,None]],1).permute(0,2,3,1).contiguous()
    keys=torch.zeros_like(zt,dtype=torch.long)
    params=(torch.cuda.current_stream().cuda_stream,w,h,*k)
    for lag in LAGS:
        if online:
            if lag>len(state.observed):continue
            past,a=state.observed[-lag]
            start=0
        else:
            if lag>=t:continue
            past,a=cur[:-lag],pose[:-lag]
            start=lag
        launch(lib.project4,params+(t-start,),[past,cur[start:],a,pose[start:],zt[start:],keys[start:]],lag,0)
    if online:state.observed.append((cur,pose))
    if mode!='local':
        launch(lib.map5,params+(t,),[cur,pose,zt,keys,state.owners,state.cells],state.step+1)
    state.step+=t
    base=src.new_empty((t,h,w,48))
    launch(lib.compose4,params+(t,),[cur,mesh,keys,base],4)
    features=base.permute(0,3,1,2)
    # Keep the selector at its training scale. Sample the original RGB candidates
    # at native resolution, even for the 832 pixel-wide input.
    if w>416:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=detail.a(F.interpolate(features,(256,416),mode='bilinear',align_corners=False))
            b=detail.b(a)
            c=detail.c(b)
            e=detail.e(torch.cat([c,resize(detail.d(c),c)],1))
            f=detail.f(torch.cat([b,resize(e,b)],1))
            raw=F.pixel_shuffle(detail.head(detail.g(torch.cat([a,resize(f,a)],1))),2)
        raw=resize(raw.float(),features)
        mixture=(features[:,:24].unflatten(1,(8,3))*raw[:,:8].softmax(1)[:,:,None]).sum(1)
        prediction=torch.where(valid[:,None],known,(mixture+.16*raw[:,8:].tanh()).clamp(0,1))
    else:
        prediction=detail(dict(inputs=features,known=known,valid=valid[:,None]))
    raw=prediction.permute(0,2,3,1).contiguous()
    cold=state.last is None
    old,prev_pose=(raw[:1],pose[:1]) if cold else (state.last,state.last_pose)
    f=raw.new_empty((t,h,w,24))
    launch(lib.fuse5,params+(t,),[raw,old,pose,prev_pose,cur,keys,base,f],int(cold))
    state.last=raw[-1:]
    state.last_pose=pose[-1:]
    return f,valid[:,None],dict(ids=ids,rows=rows,age=((keys>>24)&255).byte(),vehicle=dyn[:,0])


"""Layered geometry and independent object history for the +1.5 m camera."""
import ctypes as ct
from functools import lru_cache
import weakref
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
from v5_engine import Temporal,lib
from v4_render import Detail,Memory,load,sample,launch,P,I,LAGS,inputs
from v4_network import block,resize,pair,observations,byte,INPUT_KEYS
from v6_common import ROOT,OUT,V5
from v6_front import front


def tracker_api(name='tracks.so'):
    api=ct.CDLL(str(ROOT/name))
    api.init5.restype=P
    api.init5.argtypes=[]
    api.free5.argtypes=[P]
    api.free5.restype=None
    api.tracks6.argtypes=[P,I]+[ct.c_float]*4+[P]*6
    api.tracks6.restype=None
    return api


TRACKER=tracker_api()
TRAIN_TRACKER=tracker_api('tracks_train.so')
FINISH=ct.CDLL(str(ROOT/'finish.so')).finish6
FINISH.argtypes=[P,I,I]+[ct.c_float]*4+[P]*10+[I,ct.c_float]
FINISH.restype=I


class Scene(Memory):
    def __init__(self,training=False):
        super().__init__()
        self.tracker=TRAIN_TRACKER if training else TRACKER
        self.previous={}
        self.handle=self.tracker.init5()
        weakref.finalize(self,self.tracker.free5,self.handle)
        self.cells=torch.empty((1<<19,4),device='cuda')
        self.owners=torch.zeros(1<<19,dtype=torch.long,device='cuda')
        self.step=0
        self.last=None
        self.last_pose=None

    def instances(self,prob,v,x,z,poses,k,inv):
        n,h,w=z.shape
        depth=5/inv
        pack=torch.cat([1-prob[:,:1],v,prob[:,2:],depth,x[:,:3]],1)
        cpu=pack.permute(0,2,3,1).contiguous().cpu().numpy()
        poses=np.ascontiguousarray(poses.cpu().numpy(),dtype='float32')
        velocity=np.zeros((n,128,208,2),'float32')
        ids=np.zeros((n,128,208),'int32')
        rows=np.zeros((n,48,16),'float32')
        cloud=np.zeros((n,128,208,5),'float32')
        fx,fy,cx,cy=k
        self.tracker.tracks6(self.handle,n,fx*208/w,fy*128/h,cx*208/w,cy*128/h,
                        *(a.ctypes.data for a in (cpu,poses,velocity,ids,rows,cloud)))
        vec=torch.from_numpy(velocity).cuda().permute(0,3,1,2)
        mask=torch.from_numpy(ids).cuda()[:,None]>0
        presence=torch.where(mask,1-prob[:,:1],(1-prob[:,:1]).clamp_max(.44))
        return torch.cat([presence,vec,torch.minimum(prob[:,2:],presence)],1),ids,rows,torch.from_numpy(cloud).cuda().permute(0,3,1,2)

@lru_cache(maxsize=16)
def rays(h,w,k):
    fx,fy,cx,cy=k
    y,x=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    x=(x+.5-cx)/fx
    y=(y+.5-cy)/fy
    den=.98480775-.17364818*y
    u=2*(cx+fx*x/den)/w-1
    v=2*(cy+fy*(.17364818+.98480775*y)/den)/h-1
    return u,v,.6*fy/(h*den)


class GeometryAdapter6(nn.Module):
    """Predict target disparity, silhouette and foreground/background appearance on a shared grid."""
    def __init__(self):
        super().__init__()
        self.a=block(44,20)
        self.b=block(20,32,2)
        self.c=block(32,48,2)
        self.d=block(48,64,2)
        self.e=block(112,40)
        self.f=block(72,28)
        self.out=nn.Sequential(block(48,20),nn.Conv2d(20,16,1))

    def logits(self,p):
        src,base,prior,valid,memory,context,k=p
        h,w=prior.shape[-2:]
        def down(x):return F.interpolate(x,(128,208),mode='bilinear',align_corners=False)
        x=torch.cat([down(base[:,12:18]),down(base[:,21:24]),down(base[:,27:48]),
                     down(prior),memory,context],1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.a(x.contiguous(memory_format=torch.channels_last))
            b=self.b(a)
            c=self.c(b)
            e=self.e(torch.cat([c,resize(self.d(c),c)],1))
            f=self.f(torch.cat([b,resize(e,b)],1))
            out=self.out(torch.cat([a,resize(f,a)],1))
        return out.float()

    def forward(self,p,mode='full'):
        src,base,prior,valid,memory,context,k=p
        h,w=prior.shape[-2:]
        y=resize(self.logits(p),src)
        # Four bounded depth proposals. A vertical gap can expose the roof below
        # it or background above it. Both hypotheses remain available.
        bottom=base[:,39:40]
        upper=base[:,38:39]
        depth_weights=y[:,:4].softmax(1)
        inv=(depth_weights*torch.cat([bottom,upper,base[:,30:31],base[:,29:30]],1)).sum(1,True)
        inv=(inv+.22*y[:,4:5].tanh()).clamp(.01,1.4)
        fg=y[:,5:6].sigmoid()
        u,v,offset=rays(h,w,tuple(k))
        # Invert the target ray for a +1.5m translation, in normalized coordinates.
        coords=torch.stack([u.expand(len(src),h,w),v-offset*inv[:,0]],-1)
        warping=sample(src,coords)
        other=resize(memory,src)
        surfel=other[:,:3]
        trust=other[:,4:5].clamp(0,1)
        observed=trust*surfel+(1-trust)*base[:,15:18]
        a=y[:,6:10].softmax(1)
        vehicle=(a[:,0:1]*prior+a[:,1:2]*base[:,15:18]+a[:,2:3]*warping+a[:,3:4]*observed)
        vehicle=(vehicle+.25*y[:,10:13].tanh()).clamp(0,1)
        b=y[:,13:16].softmax(1)
        bg=b[:,0:1]*prior+b[:,1:2]*base[:,12:15]+b[:,2:3]*warping
        if mode=='background':fg=torch.zeros_like(fg)
        rgb=fg*vehicle+(1-fg)*bg
        return torch.where(valid,prior,rgb),inv,y[:,5:6]

    def stream(self,p,state,mode='full',strength=.46):
        src,base,prior,valid,memory,context,k=p
        assert src.shape[0]==1
        h,w=src.shape[-2:]
        channels=lambda a:a.permute(0,2,3,1).contiguous()
        payload=[channels(src),channels(base),prior.contiguous(),channels(memory),channels(self.logits(p))]
        prev=state.previous.get(mode)
        raw=torch.empty_like(payload[2])
        final=torch.empty_like(raw)
        inv=raw.new_empty(1,1,h,w)
        logit=torch.empty_like(inv)
        status=FINISH(torch.cuda.current_stream().cuda_stream,w,h,*k,
                      *(a.data_ptr() for a in payload),None if prev is None else prev.data_ptr(),
                      raw.data_ptr(),final.data_ptr(),inv.data_ptr(),logit.data_ptr(),int(mode=='background'),strength)
        if status:raise RuntimeError(f'finish6: {status}')
        state.previous[mode]=raw
        return final,inv,logit,raw


def models(train=False):
    temporal=Temporal()
    temporal.load_state_dict(load_file(V5/'weights/temporal.safetensors'))
    temporal=temporal.to('cuda',memory_format=torch.channels_last).eval().requires_grad_(False)
    layer=GeometryAdapter6()
    if not train:layer.load_state_dict(load_file(OUT/'layer.safetensors'))
    layer=layer.to('cuda',memory_format=torch.channels_last).train(train).requires_grad_(train)
    return front(),load(Detail(),'refine'),temporal,layer


@torch.no_grad()
def prepare(nets,d,k,state=None,mode='full'):
    # Same photometric prior as V5. Mesh and coverage are computed from the
    # original depth to pin observed pixels; corrected depth is used for history.
    motion,detail,temporal,_=nets
    online=state is not None
    if state is None:state=Scene(training=True)
    src,z,pose=observations(d)
    t,_,h,w=src.shape
    assert not online or t==1
    pose=pose.contiguous()
    x,prev=pair(src,z,pose,k,state.prev)
    logits,v,inv=motion(x)
    prob=logits.softmax(1)
    if mode=='depth_off':inv=x[:,3:4].clamp_min(.01)
    tracking_inv=.6*x[:,3:4].clamp_min(.01)+.4*inv if online else inv
    fields,ids,rows,cloud=state.instances(prob,v,x,z,d['src_pose'],k,tracking_inv)
    if mode=='no_cloud':cloud=torch.zeros_like(cloud)
    context=torch.cat([x[:,:3],inv,fields[:,:1],fields[:,3:4]],1)
    state.prev=prev
    dyn=resize(fields,src)
    corrected=(5/resize(inv,src).clamp_min(.01)).clamp(.5,500.)
    if mode=='depth_off':corrected=z[:,None]
    elif online:corrected=torch.where(dyn[:,:1]>.5,corrected,z[:,None])
    cur=torch.cat([src,corrected,dyn],1).permute(0,2,3,1).contiguous()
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
    prior=temporal(f,valid[:,None])
    info=dict(ids=ids,tracks=rows,vehicle=dyn[:,0],age=((keys>>24)&255).byte())
    return (src,features,prior,valid[:,None],cloud,context,k),info


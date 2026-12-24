"""Batched three-camera object votes, persistent IDs and CUDA RGB-D projection."""
import ctypes as ct
from collections import deque
import torch
import torch.nn.functional as F
from v8_build import LAGS,DELTA,GAP
from v8_depth import model as aligner,features as depth_features
from v9_boxes import model as detector
from v9_tracks import CAP,Tracker,table
from v9_common import *

cuda=ct.CDLL(str(ROOT/'memory.so')).warp9
cuda.argtypes=[ct.c_void_p,ct.c_int]+[ct.c_void_p]*10+[ct.c_int]
cuda.restype=ct.c_int


class CameraNet:
    def __init__(self,box,align):
        self.net=box
        self.align=align
        self.prev=None
        self.k=None
        v,u=torch.meshgrid(torch.arange(H,device='cuda'),torch.arange(W,device='cuda'),indexing='ij')
        self.uv=u,v

    def step(self,views):
        # Camera-major tensors, one previous frame per physical camera.
        src=[v if v is not None else views[0] for v in views]
        rgb=torch.as_tensor(np.stack([v[0] for v in src]),device='cuda')
        z=torch.as_tensor(np.stack([v[1] for v in src]),device='cuda',dtype=torch.float32)
        pose=torch.as_tensor(np.stack([v[3] for v in src]),device='cuda',dtype=torch.float32)
        K=torch.as_tensor(np.array([v[2] for v in src]),device='cuda',dtype=torch.float32)
        fx,fy,cx,cy=[k[:,None,None] for k in K.unbind(1)]
        u,v=self.uv
        x=(u[::2,::2]+1-cx)/fx
        y=(v[::2,::2]+1-cy)/fy
        small=F.avg_pool2d(torch.cat([rgb.permute(0,3,1,2).float()/255,z[:,None]],1),2)
        old,p0,k0=self.prev if self.prev is not None else (small,pose,K)
        rot=p0[:,:3,:3].transpose(1,2)
        xyz=torch.stack([x*small[:,3],y*small[:,3],small[:,3]],1).flatten(2)
        xyz=(rot@pose[:,:3,:3])@xyz+rot@(pose[:,:3,3:]-p0[:,:3,3:])
        a,b,d=xyz.view(3,3,128,208).unbind(1)
        f,g,h,j=[k[:,None,None] for k in k0.unbind(1)]
        grid=torch.stack([2*(f*a/d.clamp_min(.5)+h)/W-1,2*(g*b/d.clamp_min(.5)+j)/H-1],3)
        warped=F.grid_sample(old,grid,align_corners=False,padding_mode='border')
        delta=((warped[:,3:]-d[:,None])/d[:,None].clamp_min(.5)).clamp(-1,1)
        feat=torch.cat([small[:,:3],(5/small[:,3:]).clamp_max(1),warped[:,:3],delta,
                        (small[:,:3]-warped[:,:3])*2,x[:,None],y[:,None]],1)
        pred=self.net(feat).permute(0,2,3,1).contiguous()
        self.prev=(small,pose,K)
        if any(s is None for s in views):
            for i,s in enumerate(views):
                if s is None:small[i].copy_(old[i]);pose[i].copy_(p0[i]);K[i].copy_(k0[i])
        f=depth_features(z,u.expand_as(z),v.expand_as(z),*(p.expand_as(z) for p in (fx,fy,cx,cy)))
        corrected=(z*self.align(f).exp()).clamp(.5,180)
        return rgb,corrected,pred.cpu().numpy()


def projection(k,pose):
    m=np.eye(4)
    fx,fy,cx,cy=k
    m[0,0]=fx
    m[1,1]=fy
    m[0,2]=cx
    m[1,2]=cy
    return m@np.linalg.inv(pose)


class Engine:
    def __init__(self,nets,*,lags=LAGS,projector=cuda,tracker=None):
        self.lags=tuple(lags)
        if sorted(set(self.lags))!=list(self.lags) or not all(1<=v<=12 for v in self.lags):
            raise ValueError('expected increasing frame offsets in [1,12]')
        self.projector=projector
        self.front=CameraNet(*nets)
        self.tracker=Tracker() if tracker is None else tracker
        self.ring=deque(maxlen=13)
        self.i=0
        self.rgb=torch.empty((13,3,H,W,3),device='cuda',dtype=torch.uint8)
        self.depth=torch.empty((13,3,H,W),device='cuda')
        self.ids=torch.empty((13,3,H//2,W//2),device='cuda',dtype=torch.uint8)
        self.nearest=torch.empty((1+len(self.lags),2,H,W),device='cuda',dtype=torch.int64)

    @torch.inference_mode()
    def step(self,stamp,views,hole,variants=('full',),*,observations=None):
        stamp=int(stamp)
        if observations is None:
            rgb,z,pred=self.front.step(views)
            masks,tracks=self.tracker.update(pred,views,stamp)
        else:
            # Allow paired renderings with exactly the same RGB-D, instance masks and IDs.
            rgb,z,masks,tracks=observations
        ids,tables=table(masks,tracks,views,stamp)
        slot=self.i%13
        self.rgb[slot].copy_(rgb)
        self.depth[slot].copy_(z)
        self.ids[slot].copy_(torch.from_numpy(ids))
        self.i+=1
        # Keep the inverse camera matrix and one inverse pose per observed instance.
        cameras=[]
        for c,s in enumerate(views):
            if s is None:
                cameras.append(None)
                continue
            back=np.linalg.inv(projection(s[2],s[3]))
            objs=[(j,key,np.linalg.solve(mat,back)) for j,(key,mat) in tables[c].items()]
            cameras.append((int(s[4]),back,objs))
        self.ring.append((stamp,slot,cameras))
        group=[self.ring[-1-l] for l in (0,*self.lags) if l<len(self.ring) and stamp-self.ring[-1-l][0]<=GAP]
        n=len(group)
        mats=np.zeros((n,3,CAP,3,4),'float32')
        tags=np.full((n,3,CAP),-1,'int32')
        slots=np.full((n,3),-1,'int32')
        ages=np.zeros(n,'float32')
        proj=projection(views[0][2],views[0][3]@DELTA)[:3]
        obj={key:proj@v['mat'] for key,v in tracks.items()}
        seen=set()
        for a,(t,idx,cams) in enumerate(group):
            ages[a]=(stamp-t)*1e-9
            for c,cam in enumerate(cams):
                if cam is None:continue
                ts,back,objects=cam
                if (ts,c) in seen or stamp-ts>GAP:continue
                assert ts<=t
                seen.add((ts,c))
                slots[a,c]=3*idx+c
                mats[a,c,0]=proj@back
                tags[a,c,0]=0
                for j,key,local in objects:
                    if key in obj:
                        mats[a,c,j]=obj[key]@local
                        tags[a,c,j]=key
        to_gpu=lambda t:torch.as_tensor(t,device='cuda')
        tg,sl,ag,h=map(to_gpu,(tags,slots,ages,np.ascontiguousarray(hole,dtype=np.uint8)))
        out={}
        for mode in variants:
            matrix=mats
            if mode=='static':
                matrix=np.broadcast_to(mats[:,:,:1],mats.shape).copy()
            target=torch.empty((H,W,8),device='cuda',dtype=torch.uint8)
            args=[to_gpu(matrix),tg,sl,self.rgb,self.ids,self.depth,h,ag,self.nearest,target]
            rc=self.projector(torch.cuda.current_stream().cuda_stream,n,*(x.data_ptr() for x in args),int(mode!='unfiltered'))
            if rc:raise RuntimeError(f'warp9 CUDA error {rc}')
            out[mode]=target
        det=[]
        for key,v in tracks.items():
            det.append([key,*v['x'],*v['v'],*v['d'],*v['f'],v['age']])
        return out,ids[0],np.array([t[0] for t in tables[0].values()],np.int32),det


def models():
    return detector(),aligner()


def items(r,a,i):
    pose=a['pose'][i]
    stamp=i*50_000_000
    sensors=[]
    for j,x in enumerate([0.,-.72,.72]):
        p=pose.copy()
        p[:3,3]+=pose[:3,0]*x
        sensors.append((a['rgb'][i,j],a['z'][i,j],r['K'],p,stamp))
    return stamp,sensors


def real_views(rig,i):
    stamp=int(rig.ts[0][i])
    views=[(*rig.get(0,i),stamp)]
    for c,j in rig.sources(0,i):
        views.append((*rig.get(c,j),int(rig.ts[c][j])) if j is not None else None)
    return stamp,views

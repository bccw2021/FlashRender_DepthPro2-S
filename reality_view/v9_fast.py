"""Fixed-size graph runners and overlapping CPU side warps for 416 x 256 RGB."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import torch
from v9_common import *
from v7_project import warp
from v6_engine import prepare
from v4_raster import parallel
from camera import offset


class ReplayGraph:
    """Supports tensor outputs only. Output remains valid until the next call."""
    def __init__(self,op):
        self.op=op
        self.graph=None
        self.calls=0
    def __call__(self,*args):
        self.calls+=1
        if self.calls<=4:return self.op(*args)
        if self.graph is None:
            self.fixed=[x.clone() for x in args]
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out=self.op(*self.fixed)
        else:
            for dst,src in zip(self.fixed,args):dst.copy_(src)
        self.graph.replay()
        return self.out


class ParallelRender:
    def __init__(self,owner):
        self.pool=ThreadPoolExecutor(max_workers=2)
        self.nets=owner.nets
        self.state=owner.state
        self.engine=owner.engine
        self.engine.front.net=ReplayGraph(self.engine.front.net)
        self.fusion=owner.fusion
        self.net=owner.net
        self.sides=ReplayGraph(self.merge)
        self.last=ReplayGraph(self.output)
        self.prev=None
        self.elapsed=owner.elapsed

    def merge(self,rgb,z,aux,delta):
        ok=z.isfinite()
        one=torch.ones_like(z)
        inputs=[rgb,(1020/z).round().clamp(0,255)[None],255*ok[None],255*one[None],0*one[None]]
        for j in (0,1):inputs.extend([aux[j].permute(2,0,1),one[None]*delta[j]])
        feat=torch.cat([*inputs,one[None]*255],0)[None].float()/255
        joint=self.fusion(feat)[0]
        h=~ok
        side=h&((aux[0,:,:,4]>0)|(aux[1,:,:,4]>0))
        return torch.cat([rgb,joint[0]*255,255*h[None],255*side[None]],0).round().byte()

    def output(self,x,prev):
        return (255*self.net(x[None].float()/255,prev[None].float()/255)).round().byte()[0].permute(1,2,0).contiguous()

    def run(self,front,aux,stamp,start):
        t=perf_counter()
        rgb,z,k,pose=front
        dest=pose@offset(1.5,10.)
        tasks=[self.pool.submit(warp,v[0],k,dest) if v else None for v in aux]
        uv=np.full((H,W,2),-1.,'float32')
        zt=np.full((H,W),np.inf,'float32')
        parallel(W,H,*k,1.5,np.deg2rad(10.),1.08,z,uv,zt)
        obs={k:torch.from_numpy(v)[None] for k,v in
             dict(src=rgb,z=z,uv=uv,z_target=zt,src_pose=pose).items()}
        p,_=prepare(self.nets,obs,k,self.state)
        base=(self.nets[-1].stream(p,self.state)[0][0].clamp(0,1)*255).round()
        sides=np.stack([f.result() if f else np.zeros((H,W,6),'uint8') for f in tasks])
        age=[min(255,round(v[1]/1e6*2)) if v else 0 for v in aux]
        fixed=self.sides(base,obs['z_target'][0].cuda(),torch.from_numpy(sides).cuda(),
                         torch.tensor(age,dtype=torch.float32,device='cuda'))
        b=perf_counter()
        views=[(*front,stamp)]+[(*a[0],stamp-a[1]) if a else None for a in aux]
        features,ids,mapping,tracks=self.engine.step(stamp,views,~np.isfinite(zt))
        mem=features['full']
        c=perf_counter()
        x=torch.cat([fixed,mem.permute(2,0,1)],0)
        out=self.last(x,self.prev if self.prev is not None else x)
        self.prev=x
        row=dict(v9=out.cpu().numpy(),mask=((fixed[7]>0)|(mem[...,3]>0)).cpu().numpy(),
                 dynamic=(mem[...,6]>0).cpu().numpy(),tracks=tracks,ids=np.r_[np.int32(0),mapping][ids])
        self.elapsed.append([1e3*v for v in (t-start,b-t,c-b,perf_counter()-c)])
        return row

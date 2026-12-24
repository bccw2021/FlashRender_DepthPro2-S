"""Three cameras -> +1.5m, 10 degree down view. Raw replay and cached-input export."""
from collections import defaultdict
from time import perf_counter
import hashlib
import torch
import argparse
from v3_demo import depth_model,KVCache,autocast_for,to_normalized_tensor
from v6_engine import models,prepare,Scene
from v4_raster import parallel
from v7_index import image
from v7_net import network,tensor,byte,active
from v7_project import *
from camera import offset


class Stream7:
    """One instance per drive. Feed synchronized, calibrated RGB at 416 x 256.
    A sensor is (stamp_ns, rgb, intrinsics, local_c2w); RGB is HWC uint8.
    Side tuple order is left, right. Optional missing sensors are omitted.
    """
    def __init__(self,nets,fusion,depth=None):
        self.depth=depth
        self.nets=nets
        self.fusion=fusion
        self.state=Scene()
        self.cache=defaultdict(lambda:KVCache(16))
        self.recent={}

    def decode(self,c,s):
        stamp,rgb,k,pose=s
        if c in self.recent:
            old,view=self.recent[c]
            if old==stamp:return view
            if stamp<old:raise ValueError('out-of-order input')
        if rgb.shape!=(H,W,3) or rgb.dtype!=np.uint8:raise ValueError('expected RGB 416 x 256')
        x=to_normalized_tensor(rgb,torch.device('cuda'))[None]
        with autocast_for(x.device,self.depth.precision)():
            taps,grid=self.depth.encoder.encode(x,self.cache[c])
        z=k[0]/(W*self.depth.decode_frame(taps,grid)[0,0])
        view=rgb,z.clamp(.5,180.).half().float().cpu().numpy(),k,pose
        self.recent[c]=(stamp,view)
        return view

    @torch.inference_mode()
    def step(self,center,left=None,right=None):
        if 0 in self.recent and center[0]<=self.recent[0][0]:raise ValueError('center must advance')
        # Validate the whole timestamp group before advancing any encoder's KV cache.
        for i,s in enumerate((center,left,right)):
            if s is None:continue
            if s[0]>center[0]:raise ValueError('future image')
            if center[0]-s[0]>110_000_000:continue
            if i in self.recent and s[0]<self.recent[i][0]:raise ValueError('out-of-order input')
            if s[1].shape!=(H,W,3) or s[1].dtype!=np.uint8:raise ValueError('expected RGB 416 x 256')
            if len(s[2])!=4 or s[3].shape!=(4,4):raise ValueError('expected intrinsics and 4x4 pose')
        front=self.decode(0,center)
        aux=[]
        for i,s in enumerate((left,right),1):
            if s is None or center[0]-s[0]>110_000_000:
                aux.append(None)
                continue
            aux.append((self.decode(i,s),center[0]-s[0]))
        return self.render(front,aux)

    @torch.inference_mode()
    def render(self,front,aux):
        rgb,z,k,pose=front
        uv=np.full((H,W,2),-1.,'float32')
        zt=np.full((H,W),np.inf,'float32')
        parallel(W,H,*k,1.5,np.deg2rad(10.),1.08,z,uv,zt)
        obs={k:torch.from_numpy(v)[None] for k,v in
             dict(src=rgb,z=z,uv=uv,z_target=zt,src_pose=pose).items()}
        p,_=prepare(self.nets,obs,k,self.state)
        base=byte(self.nets[-1].stream(p,self.state)[0])[0]
        dest=pose@offset(1.5,10.)
        side=[warp(q[0],k,dest) if q is not None else np.zeros((H,W,6),'uint8') for q in aux]
        proj=primary(base,zt)
        feat=encode(proj,side,[0]+[q[1] if q else 0 for q in aux],True)
        x=tensor(feat[None])
        pred,w=self.fusion(x)
        y=byte(pred)[0]
        mask=active(x)[0,0].cpu().numpy()
        assert np.array_equal(y[~mask],base[~mask])
        vis=np.where(side[0][:,:,4:5]>=side[1][:,:,4:5],side[0][:,:,:3],side[1][:,:,:3])
        holes=~np.isfinite(zt)
        return dict(base=base,joint=y,mask=mask,holes=holes,warped=vis,weights=byte(w)[0])


def inputs_at(rig,i):
    t=rig.ts[0][i]
    return [(a,j,int(t-rig.ts[a][j])) if j is not None else None for a,j in rig.sources(0,i)]


def benchmark(meta,nets,fusion,depth):
    # Decode all three raw streams. Reuse an earlier side frame only when its timestamp repeats.
    rig=Rig(meta)
    stream=Stream7(nets,fusion,depth)
    times=[]
    digests=[]
    def get(c,i):
        return int(rig.ts[c][i]),image(meta,c,i),rig.k[c],rig.poses[c][i]
    for i in range(91):
        start=perf_counter()
        refs=inputs_at(rig,i)
        out=stream.step(get(0,i),*(get(*item[:2]) if item else None for item in refs))
        times.append((perf_counter()-start)*1000)
        digests.append(hashlib.sha256(out['joint'].tobytes()).hexdigest())
    costs=times[10:]
    return dict(ms=costs,warmup=10,frames=len(costs),fps=1000/np.mean(costs),median=float(np.median(costs)),
                p95=float(np.percentile(costs,95)),over50=int(sum(ms>50 for ms in costs)),digests=digests)


def replay(meta,nets,fusion,bench):
    rig=Rig(meta)
    n=len(rig.ts[0])
    fps=1e9/np.median(np.diff(rig.ts[0]))
    stream=Stream7(nets,fusion)
    frames=[]
    for i in range(n):
        refs=inputs_at(rig,i)
        aux=[(rig.get(*q[:2]),q[2]) if q else None for q in refs]
        row=stream.render(rig.get(0,i),aux)
        if bench and i<len(bench['digests']):
            assert hashlib.sha256(row['joint'].tobytes()).hexdigest()==bench['digests'][i],i
        frames.append(row)
    arrays={k:np.stack([r[k] for r in frames]) for k in frames[0]}
    np.savez(ROOT/'eval'/('high_'+rig.name+'.npz'),**arrays)
    m=arrays['mask']
    h=arrays['holes']
    err=np.abs(arrays['joint'].astype('int16')-arrays['base']).mean(-1)
    return dict(name=rig.name,n=n,fps=float(fps),holes=float(h.mean()),eligible=int(m.sum()),unknown=int(h.sum()),
                coverage=float(m.sum()/h.sum()),change=float(err[m].mean()),changed=float((err[h]>0).mean()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--scene',help='Optional single drive from the test set')
    args=p.parse_args()
    allmeta=load('rigs')
    if args.scene and not any(m['name']==args.scene and m['split'] in ('external','test') for m in allmeta):
        p.error('unknown evaluation drive')
    nets=models()
    fusion=network('joint')
    av=next(m for m in allmeta if m['name']=='av2')
    bench=benchmark(av,nets,fusion,depth_model()) if args.scene in (None,'av2') else None
    if bench:
        print('raw AV2 mixed stream',bench['fps'],bench['p95'])
        save('benchmark',bench)
    rows=[]
    for meta in [av]+[r for r in allmeta if r['split']=='test']:
        if args.scene and meta['name']!=args.scene:continue
        result=replay(meta,nets,fusion,bench if meta is av else None)
        rows.append(result)
        print(result)
    if not args.scene:save('high',rows)
    print('complete')


if __name__=='__main__':main()

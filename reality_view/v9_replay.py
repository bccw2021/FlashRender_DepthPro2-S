"""Batch the depth encoder across cameras without attending to another camera's tokens."""
import torch
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from depth_pro_2.model import _normalization
from v7_high import Stream7,models as v6models,depth_model,inputs_at,image,KVCache,autocast_for
from v7_net import network as v7model,byte
from v9_engine import Engine,models
from v9_fast import ParallelRender
from v9_net import network,infer,concat_features
from v9_common import *


class BatchKV:
    """Three independent 16-frame histories. Rotate slots once when joining or splitting."""
    def __init__(self,cache):
        self.prefix={}
        self.kv={}
        self.cursor=torch.zeros(1,dtype=torch.long,device='cuda')
        self.steps=0
        for k in cache[0].seen:
            ps=[]
            vs=[]
            for c in range(3):
                src=cache[c]
                off=src.seen[k]%16
                p=src.prefix[k]
                ps.append(p.roll(-off,0))
                n=p.shape[2]
                v=src.kv[k]
                count=(v.shape[3]-n)//16
                vs.append(torch.cat([v[:,:,:,:n],v[:,:,:,n:].roll(-off*count,3)],3))
            self.prefix[k]=torch.cat(ps,1)
            self.kv[k]=torch.cat(vs,1)

    def split(self,cache):
        for c in range(3):
            for k,p in self.prefix.items():
                cache[c].prefix[k]=p[:,c:c+1].clone()
                cache[c].kv[k]=self.kv[k][:,c:c+1].clone()
                cache[c].seen[k]=16+self.steps

    def update_prefix(self,k,p):
        self.prefix[k].index_copy_(0,self.cursor,p.unsqueeze(0))
        return self.prefix[k].mean(0)

    def update(self,k,key,value,pk,pv):
        store=self.kv[k]
        n=pk.shape[2]
        store[0,:,:,:n].copy_(pk)
        store[1,:,:,:n].copy_(pv)
        patches=store[:,:,:,n:].unflatten(3,(16,key.shape[2]))
        patches.index_copy_(3,self.cursor,torch.stack([key,value]).unsqueeze(3))
        return store[0],store[1]


class Stream9(Stream7):
    """Construct one stream per drive. Feed RGB HWC, nanosecond times, K and OpenCV c2w."""
    def __init__(self,fast=True):
        super().__init__(v6models(),v7model('joint'),depth_model())
        self.engine=Engine(models())
        self.net=network()
        self.prev=None
        self.fast=fast
        self.multi=None
        self.graph=None
        self.mean,self.std=_normalization(torch.device('cuda'))
        self.elapsed=[]
        self.renderer=ParallelRender(self) if fast else None
        self.grid=(H//self.depth.encoder.patch_size,W//self.depth.encoder.patch_size)
        with autocast_for(self.mean.device,self.depth.precision)():
            self.rope=self.depth.encoder.rope.get_embed(shape=self.grid)

    def batch_depth(self):
        x=self.images.permute(0,3,1,2).contiguous().float()/255
        x=(x-self.mean)/self.std
        # Precompute the fixed-size rotary coordinates before graph capture.
        enc=self.depth.encoder
        with autocast_for(x.device,self.depth.precision)():
            tokens=enc.embed(x)
            taps=[]
            for idx,block in enumerate(enc.blocks):
                if idx in enc.cross_frame_blocks:
                    tokens=enc.cached_cross_frame_attention(idx,tokens,self.rope,self.multi)
                else:tokens=block(tokens,rope=self.rope)
                if idx in enc.reassembled_blocks:taps.append(tokens[:,enc.num_prefix_tokens:])
        inv=self.depth.decode_frame(taps,self.grid)[:,0]
        self.multi.cursor.add_(1).remainder_(16)
        return inv

    @torch.inference_mode()
    def step(self,center,left=None,right=None):
        start=perf_counter()
        views=[center,left,right]
        ready=self.fast and all(s is not None and 0<=center[0]-s[0]<=110000000
             and i in self.recent and s[0]>self.recent[i][0] and s[1].shape==(H,W,3)
             and s[1].dtype==np.uint8 and s[3].shape==(4,4) and len(s[2])==4
             and min(self.cache[i].seen.values(),default=0)>=16 for i,s in enumerate(views))
        self.start=start
        if not ready:
            if self.multi is not None:
                self.multi.split(self.cache)
                self.multi=self.graph=None
            return super().step(*views)
        if self.multi is None:
            self.multi=BatchKV(self.cache)
            self.images=torch.empty((3,H,W,3),device='cuda',dtype=torch.uint8)
        self.images.copy_(torch.from_numpy(np.stack([s[1] for s in views])))
        if self.multi.steps<4:
            inv=self.batch_depth()
        else:
            if self.graph is None:
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.result=self.batch_depth()
            self.graph.replay()
            inv=self.result
        self.multi.steps+=1
        fx=torch.tensor([s[2][0] for s in views],device='cuda',dtype=torch.float32)
        z=(fx[:,None,None]/(W*inv)).clamp(.5,180.).half().float().cpu().numpy()
        for c,(stamp,rgb,k,pose) in enumerate(views):
            self.recent[c]=stamp,(rgb,z[c],k,pose)
        return self.render(self.recent[0][1],[(self.recent[i][1],center[0]-views[i][0]) for i in (1,2)])

    def render(self,front,aux):
        if self.renderer is not None:
            return self.renderer.run(front,aux,self.recent[0][0],self.start)
        t=perf_counter()
        src=super().render(front,aux)
        b=perf_counter()
        stamp=self.recent[0][0]
        views=[(*front,stamp)]+[(*a[0],stamp-a[1]) if a else None for a in aux]
        features,ids,mapping,tracks=self.engine.step(stamp,views,src['holes'])
        mem=features['full'].cpu().numpy()
        c=perf_counter()
        x=concat_features(np.concatenate([src['base'],src['joint'],src['holes'][...,None].astype('uint8')*255,
                                        src['mask'][...,None].astype('uint8')*255],-1),mem)
        out=byte(infer(self.net,x[None],self.prev))[0]
        self.prev=x
        self.elapsed.append([1e3*v for v in (t-self.start,b-t,c-b,perf_counter()-c)])
        return dict(v9=out,mask=src['mask']|(mem[...,3]>0),dynamic=mem[...,6]>0,tracks=tracks,
                    ids=np.r_[np.int32(0),mapping][ids])


def benchmark(meta,fast,pipeline=False):
    stream=Stream9(fast)
    rig=Rig(meta)
    def sensor(c,i):
        return int(rig.ts[c][i]),image(meta,c,i),rig.k[c],rig.poses[c][i]
    timings=[]
    frames=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        def submit(i):
            refs=inputs_at(rig,i)
            return [pool.submit(sensor,0,i)]+[pool.submit(sensor,*r[:2]) if r else None for r in refs]
        pending=None
        for i in range(105):
            start=perf_counter()
            futures=pending or submit(i)
            pending=submit(i+1) if pipeline and 24<=i<104 else None
            out=stream.step(*(f.result() if f else None for f in futures))
            timings.append(1e3*(perf_counter()-start))
            frames.append(out['v9'])
            if i in (0,16,21,50):print('frame',i,timings[-1],stream.elapsed[-1])
    ms=timings[24:]
    row=dict(fast=fast,pipeline=pipeline,warmup=24,frames=len(ms),fps=1000/np.mean(ms),median=np.median(ms),p95=np.percentile(ms,95),
             ms=ms,stages=np.mean(np.array(stream.elapsed[24:]),axis=0).tolist(),warm_ms=timings[:24])
    if fast:
        for i in range(105,112):
            refs=inputs_at(rig,i)
            args=[sensor(*r[:2]) if r else None for r in refs]
            if i==105:args[0]=None
            out=stream.step(sensor(0,i),*args)
            assert out['v9'].shape==(H,W,3)
        try:stream.step(sensor(0,111))
        except ValueError:pass
        else:raise AssertionError('duplicate timestamp')
    print('benchmark',fast,row['fps'],row['p95'],row['stages'])
    return row,np.stack(frames)


def main():
    meta=next(x for x in old('rigs') if x['name']=='av2')
    regular,base=benchmark(meta,False)
    fast,live=benchmark(meta,True)
    pipe,seq=benchmark(meta,True,True)
    assert np.array_equal(live,seq)
    with np.load(ROOT/'eval/high_av2.npz') as a:
        cached=a['full'][:len(base)]
    variants={}
    for name,x,y in [('serial_to_cache',base,cached),('parallel_to_serial',live,base)]:
        diff=np.abs(x.astype('int16')-y)
        variants[name]=dict(mae=float(diff.mean()),max=int(diff.max()),fraction=float((diff>0).any(-1).mean()))
    save('benchmark',dict(serial=regular,parallel=fast,pipeline=pipe,errors=variants))
    write(ROOT/'eval/stream.npz',serial=base,parallel=live)
    print('complete',variants)


if __name__=='__main__':main()

"""Overlap depth of t+1 with rendering of t. One producer, one causal renderer.
After startup, each renderer call receives only its own timestamp's immutable RGB-D packet.
"""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import torch
from v9_replay import Stream9,inputs_at,image
from v9_common import *
from mid_report import encode_mp4


class Split(Stream9):
    def __init__(self):
        super().__init__()
        self.depth_stream=torch.cuda.Stream()
    def render(self,front,aux):
        return front,aux,self.recent[0][0]
    @torch.inference_mode()
    def finish(self,packet):
        return self.renderer.run(*packet,perf_counter())['v9']
    def depth_only(self,futures):
        with torch.cuda.stream(self.depth_stream):
            packet=self.step(*(f.result() if f else None for f in futures))
        return packet


if __name__=='__main__':
    meta=next(a for a in old('rigs') if a['name']=='av2')
    rig=Rig(meta)
    n=len(rig.ts[0])
    warm=24
    stream=Split()
    def sensor(c,i):
        return int(rig.ts[c][i]),image(meta,c,i),rig.k[c],rig.poses[c][i]
    def submit(i):
        refs=inputs_at(rig,i)
        return [pool.submit(sensor,0,i)]+[pool.submit(sensor,*r[:2]) if r else None for r in refs]
    with ThreadPoolExecutor(max_workers=3) as pool,ThreadPoolExecutor(max_workers=1) as depth_worker:
        boot=perf_counter()
        frames=[stream.finish(stream.step(*(f.result() if f else None for f in submit(i)))) for i in range(warm)]
        torch.cuda.synchronize()
        timing=[]
        latency=[]
        start=last=perf_counter()
        queue=[start]
        cur=depth_worker.submit(stream.depth_only,submit(warm))
        for i in range(warm,n):
            if i+1<n:
                queue.append(perf_counter())
                nxt=depth_worker.submit(stream.depth_only,submit(i+1))
            packet=cur.result()
            cur=nxt
            frames.append(stream.finish(packet))
            end=perf_counter()
            timing.append((end-last)*1e3)
            latency.append((end-queue[i-warm])*1e3)
            last=end
    y=np.stack(frames)
    with np.load(ROOT/'eval/stream.npz') as a:assert np.array_equal(a['parallel'],y[:105])
    with np.load(ROOT/'eval/high_av2.npz') as a:err=np.abs(y.astype('int16')-a['full'])
    r=dict(n=n,warmup=warm,frames=n-warm,fps=(n-warm)/(end-start),with_warmup=n/(end-boot),
           ms=timing,p95=np.percentile(timing,95),over50=int(sum(v>50 for v in timing)),latency=latency,
           latency_p95=np.percentile(latency,95),mae=err.mean(),max=int(err.max()))
    print({k:v for k,v in r.items() if not isinstance(v,list)})
    import hashlib
    r['sha256']=hashlib.sha256(y.tobytes()).hexdigest()
    save('overlap',r)
    write(ROOT/'eval/overlap.npz',rgb=y)
    print('complete')

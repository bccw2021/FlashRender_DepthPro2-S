"""Full AV2 drive. Throughput from first submit to final output includes the drain."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from v9_replay import Stream9,inputs_at,image
from v11_common import *
from v9_fast import ParallelRender
from v11_train import network
from v11_build import engine,model,aligner


class Stream11(Stream9):
    """Use the V9 camera cache and renderer with the trained V11 stages."""
    def __init__(self,fast=True):
        super().__init__(fast=False)
        self.fast=fast
        self.engine=engine((model(),aligner()))
        self.net=network()
        self.renderer=ParallelRender(self) if fast else None

    def step(self,center,left=None,right=None):
        result=super().step(center,left,right)
        result['v11']=result.pop('v9')
        return result

from mid_report import encode_mp4


if __name__=='__main__':
    meta=next(a for a in old('rigs') if a['name']=='av2')
    rig=Rig(meta)
    stream=Stream11()
    n=len(rig.ts[0])
    warm=24
    frames=[]
    def sensor(c,i):
        return int(rig.ts[c][i]),image(meta,c,i),rig.k[c],rig.poses[c][i]
    def submit(i):
        return [pool.submit(sensor,0,i)]+[pool.submit(sensor,*r[:2]) if r else None for r in inputs_at(rig,i)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        timing=[]
        latency=[]
        boot=perf_counter()
        for i in range(warm):
            frames.append(stream.step(*(x.result() if x else None for x in submit(i)))['v11'])
        start=last=queued=perf_counter()
        futures=submit(warm)
        for i in range(warm,n):
            stamp=perf_counter()
            nxt=submit(i+1) if i+1<n else None
            out=stream.step(*(f.result() if f else None for f in futures))
            frames.append(out['v11'])
            end=perf_counter()
            timing.append((end-last)*1000)
            latency.append((end-queued)*1000)
            last=end
            queued=stamp
            futures=nxt
    y=np.stack(frames)
    write(ROOT/'eval/stream.npz',rgb=y)
    with np.load(ROOT/'eval/high_av2.npz') as a:err=np.abs(y.astype('int16')-a['full'])
    r=dict(n=n,warmup=warm,frames=n-warm,fps=(n-warm)/(end-start),with_warmup=n/(end-boot),
           ms=timing,p95=np.percentile(timing,95),over50=int(sum(v>50 for v in timing)),latency=latency,
           latency_p95=np.percentile(latency,95),mae=err.mean(),max=int(err.max()))
    print({k:v for k,v in r.items() if not isinstance(v,list)})
    import hashlib
    r['sha256']=hashlib.sha256(y.tobytes()).hexdigest()
    save('sustained',r)
    encode_mp4(ROOT/'media/high_av2.fast.mp4',y,20)
    print('complete')

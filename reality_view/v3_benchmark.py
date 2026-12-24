"""No teacher or precomputed depth inputs. Cached V2 time is historical context only."""
import hashlib
import json
import time
import numpy as np
import torch
from v3_demo import city,frames,Stream,model,depth_model,ROOT
from v3_model import V2


def benchmark(net,depth,full,renderer=Stream,folder=ROOT,history=8):
    name='city832' if full else 'city'
    video,poses,k=city(full)
    meta=json.loads((V2/'runs/holes/output'/(name+'_81.json')).read_text())
    t=time.perf_counter()
    rgb=np.stack(list(frames(video,len(poses),not full)))
    decode=time.perf_counter()-t
    assert hashlib.sha256(rgb.tobytes()).hexdigest()==meta['source_hash']
    warmup=renderer(depth,net,k)
    for a,b in zip(rgb[:10],poses):warmup.step(a,b)
    del warmup
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stream=renderer(depth,net,k)
    start=time.perf_counter()
    result=np.stack([stream.step(a,b) for a,b in zip(rgb,poses)])
    torch.cuda.synchronize()
    total=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    costs=np.array(stream.cost)
    assert len(result)==81 and len(stream.history)==history
    old=meta['render_s']+meta['decoder_s']
    depth_s,raster_s,render_s=costs.sum(0)
    timing=dict(total_s=total,decode_s=decode,fps=len(result)/total,with_decode_fps=len(result)/(total+decode),
                render_s=render_s,depth_s=depth_s,raster_s=raster_s,peak_MiB=peak,v2_s=old,
                median_ms=float(np.median(costs.sum(1))*1000),p95_ms=float(np.percentile(costs.sum(1),95)*1000),
                shape=list(result.shape),source_hash=meta['source_hash'],
                frame_ms=(costs.sum(1)*1000).tolist())
    np.save(folder/(name+'_stream.npy'),result)
    print(name,timing['fps'],timing['with_decode_fps'])
    return timing


def run(net,renderer=Stream,folder=ROOT,history=8):
    depth=depth_model()
    print(torch.cuda.get_device_name())
    rows={}
    for full in (False,True):
        name='city832' if full else 'city'
        trials=[benchmark(net,depth,full,renderer,folder,history) for _ in range(3)]
        stats={k:float(np.mean([r[k] for r in trials])) for k in
               ('total_s','decode_s','depth_s','render_s','raster_s','v2_s')}
        elapsed=[v for row in trials for v in row['frame_ms']]
        stats.update(fps=81/stats['total_s'],with_decode_fps=81/(stats['total_s']+stats['decode_s']),
                     p95_ms=float(np.percentile(elapsed,95)),median_ms=float(np.median(elapsed)),
                     over50=sum(v>50 for v in elapsed),peak_MiB=max(r['peak_MiB'] for r in trials),trials=trials)
        rows[name]=stats
        print(name,stats['fps'],stats['with_decode_fps'],stats['p95_ms'],stats['over50'])
    (folder/'benchmark.json').write_text(json.dumps(rows,indent=2))
    print('complete')


if __name__=='__main__':run(model())

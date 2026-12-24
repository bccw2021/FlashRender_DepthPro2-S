"""V8 streaming API. LiDAR is used for training and offline scoring only."""
import hashlib
from time import perf_counter
import torch
from v8_common import *
from v7_high import Stream7,models,depth_model,inputs_at,image
from v7_net import network as fusion,byte
from v8_depth import model
from v8_build import Bank,encode
from v8_net import network,infer,inject


class Refiner:
    def __init__(self,align,net):
        self.align=align
        self.net=net
        self.bank=Bank()
        self.prev=None

    @torch.inference_mode()
    def step(self,stamp,views,base,joint,holes,mask):
        if self.align is not None:
            corrected=self.align.correct(np.stack([s[1] for s in views if s is not None]),
                                         [s[2] for s in views if s is not None])
            z=iter(corrected)
            views=[(s[0],next(z),*s[2:]) if s is not None else None for s in views]
        mem,d=self.bank.step(stamp,views,holes)
        feat=encode(base,joint,holes,mask,mem)
        pred,w=infer(self.net,feat[None],self.prev)
        self.prev=feat
        y=byte(pred)[0]
        extra=mem[...,3]>0
        assert np.array_equal(y[~(mask|extra)],base[~(mask|extra)])
        return dict(v8=inject(y,mem[...,:3],extra&~mask),learned=y,memory=mem[...,:3].copy(),count=mem[...,3]//51,
                    weight=byte(w[:,2:3])[0,:,:,0],z=d.astype('float16'))


class Stream8(Stream7):
    """One calibrated, causal RGB-only pipeline per drive."""
    def __init__(self):
        super().__init__(models(),fusion('joint'),depth_model())
        self.refiner=Refiner(model(),network('temporal'))

    @torch.inference_mode()
    def render(self,front,aux):
        src=super().render(front,aux)
        stamp=self.recent[0][0]
        views=[(*front,stamp)]+[(*a[0],stamp-a[1]) if a else None for a in aux]
        new=self.refiner.step(stamp,views,src['base'],src['joint'],src['holes'],src['mask'])
        return {**src,**new}


def benchmark():
    meta=next(s for s in old('rigs') if s['name']=='av2')
    rig=Rig(meta)
    stream=Stream8()
    def sensor(c,i):
        return int(rig.ts[c][i]),image(meta,c,i),rig.k[c],rig.poses[c][i]
    times=[]
    digests=[]
    for i in range(91):
        start=perf_counter()
        refs=inputs_at(rig,i)
        out=stream.step(sensor(0,i),*(sensor(*p[:2]) if p else None for p in refs))
        times.append((perf_counter()-start)*1e3)
        digests.append(hashlib.sha256(out['v8'].tobytes()).hexdigest())
    for i in range(91,108):out=stream.step(sensor(0,i))
    assert not out['mask'].any() and out['weight'].shape==(H,W)
    times=times[10:]
    return dict(frames=len(times),fps=1000/np.mean(times),p95=float(np.percentile(times,95)),
                median=float(np.median(times)),ms=times,digests=digests)


def lidar_metrics(raw,z,side):
    values={k:[] for k in ['raw','align','new']}
    for row in load('lidar'):
        if row['c'] or row['split']!='test':continue
        i=row['i']
        with np.load(ROOT/'lidar'/("%03d.npz"%row['n'])) as a:
            ix=a['hi']
            gt=a['hz']
        u,v=raw[i].ravel()[ix],z[i].ravel()[ix]
        common=(u>0)&(v>0)
        extra=(v>0)&(~side[i].ravel()[ix])
        for key,p,valid in [('raw',u,common),('align',v,common),('new',v,extra)]:
            values[key].append(p[valid]/gt[valid])
    result={}
    for key,ratios in values.items():
        a=np.concatenate(ratios)
        result[key]=dict(n=len(a),absrel=float(abs(1-a).mean()),delta=float((np.maximum(a,1/a)<1.25).mean()))
    return result


def replay(rig,align,net,bench):
    name=rig.name
    engine=Refiner(align,net)
    raw=Bank()
    with np.load(V7/'eval'/('high_'+name+'.npz')) as a:
        base,v7,holes,side=(a[k] for k in ['base','joint','holes','mask'])
    output=[]
    uncorrected=[]
    for i,t in enumerate(rig.ts[0]):
        views=[(*rig.get(0,i),t)]
        for c,j in rig.sources(0,i):
            views.append((*rig.get(c,j),rig.ts[c][j]) if j is not None else None)
        row=engine.step(t,views,base[i],v7[i],holes[i],side[i])
        if bench and i<len(bench['digests']):
            assert hashlib.sha256(row['v8'].tobytes()).hexdigest()==bench['digests'][i],i
        output.append(row)
        uncorrected.append(raw.step(t,views,holes[i])[1].astype('float16'))
    raw_z=np.stack(uncorrected)
    a={k:np.stack([s[k] for s in output]) for k in output[0]}
    write(ROOT/'eval'/('high_'+name+'.npz'),**a)
    new=(a['count']>0)&~side
    assert not (new&~holes).any()
    n=int(holes.sum())
    diff=np.abs(a['v8'].astype('int16')-v7).mean(-1)
    result=dict(name=name,frames=len(base),holes=n,v7=int(side.sum()),new=int(new.sum()),
                raw=int(((raw_z>0)|side).sum()),changed=int((new&(diff>0)).sum()),
                direct_changed=int((new&(a['learned']!=a['v8']).any(-1)).sum()),change=float(diff[new].mean()) if new.any() else 0.,
                mean_weight=float(a['weight'][new].mean()/255) if new.any() else 0.)
    if name=='av2':result['sparse']=lidar_metrics(raw_z,a['z'],side)
    return result


if __name__=='__main__':
    bench=benchmark()
    save('benchmark',bench)
    print('raw stream',bench['fps'],bench['p95'])
    align=model()
    net=network('temporal')
    rows=[]
    pool=rigs()
    for name in ['av2']+[k for k in pool if k!='av2']:
        r=replay(pool[name],align,net,bench if name=='av2' else None)
        rows.append(r)
        print(r)
    save('high',rows)
    print('complete')

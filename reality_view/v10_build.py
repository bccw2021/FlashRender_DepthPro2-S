"""Cache camera-only vehicle projections and matching RGB baselines for new logs."""
import ctypes as ct
from time import monotonic
import hashlib
import torch
from v10_common import *
from v10_detection import decoder
from v10_boxes import model
from v9_engine import Engine,items,real_views,cuda,aligner,models,LAGS
from v9_tracks import Tracker
from v7_high import Stream7,models as frontnets
from v7_net import network as side_model
from v8_replay import Refiner,network as net8
from v9_net import source as source9

wide=ct.CDLL(str(ROOT/'memory.so')).warp9
wide.argtypes=cuda.argtypes
wide.restype=cuda.restype


def engine(nets,sparse=False):
    return Engine(nets,lags=LAGS if sparse else range(1,13),projector=wide,tracker=Tracker(decode=decoder()))


def high_names():
    return ['high_'+r['name'] for r in load8('high')]+['high_'+r['name'] for r in load('rigs') if r['split'] in ('test','extra')]


def source(key):
    if key.startswith('high_log'):
        with np.load(ROOT/'data'/(key+'.ref.npz')) as a:return a['base']
    return source9(key)


@torch.inference_mode()
def reference(key,rig):
    path=ROOT/'data'/(key+'.ref.npz')
    if path.exists():return
    base=Stream7(front_models,side,None)
    static=Refiner(nets[1],temporal8)
    original=Engine(nets9)
    records=[]
    for i in range(len(rig.ts[0])):
        stamp,v=real_views(rig,i)
        prior=base.render(v[0][:4],[(a[:4],stamp-a[4]) if a else None for a in v[1:]])
        h,mask=prior['holes'],prior['mask']
        a=static.step(stamp,v,prior['base'],prior['joint'],h,mask)
        b,_,_,_=original.step(stamp,v,h)
        records.append(dict(base=np.concatenate([prior['base'],prior['joint'],h[...,None].astype('uint8')*255,
                                                 mask[...,None].astype('uint8')*255],-1),
                            v8=a['v8'],count=a['count'],m9=b['full'].cpu().numpy(),front=v[0][0]))
    write(path,**{k:np.stack([a[k] for a in records]) for k in records[0]})


def cache(key,seq,holes,ablate):
    path=ROOT/'data'/(key+'.npz')
    if path.exists() and path.with_suffix('.json').exists() and load('data/'+key)['hash']==revision:return
    main=engine(nets)
    reduced=engine(nets,True) if ablate else None
    rows=[]
    track=[]
    for i,h in enumerate(holes):
        stamp,v=seq(i)
        modes=('full','static') if ablate else ('full',)
        m,ids,index,tracks=main.step(stamp,v,h,modes)
        if reduced is not None:
            short,_,_,_=reduced.step(stamp,v,h)
            m['short']=short['full']
        rows.append(dict(ids=np.r_[np.int32(0),index][ids],**{k:x.cpu().numpy() for k,x in m.items()}))
        track.append([np.asarray(a,dtype=float).tolist() for a in tracks])
    data={k:np.stack([a[k] for a in rows]) for k in rows[0]}
    for mode,x in data.items():
        if mode=='ids':continue
        assert not x[:2,...,3].any() and not ((x[...,3]>0)&~holes).any()
    write(path,**data)
    save('data/'+key,dict(hash=revision,tracks=track))


if __name__=='__main__':
    nets=model(),aligner()
    start=monotonic()
    revision=hashlib.sha256((WEIGHTS/'instances.safetensors').read_bytes()+json.dumps(load('settings')['chosen']).encode()
                            +Path(__file__).read_bytes()+(ROOT/'memory.so').read_bytes()).hexdigest()
    for i,r in enumerate(jobs('train','val','test','confirm','long')):
        a=sensors(r)
        cache(r['id'],lambda j:items(r,a,j),a['hole'],r['split'] not in ('train','val'))
        if i%25==0:print(i,r['id'],round(monotonic()-start,1))
    print('sim complete')
    front_models=frontnets()
    side=side_model('joint')
    temporal8=net8('temporal')
    nets9=models()
    cams={**rigs(),**cameras()}
    for key in high_names():
        rig=cams[key[5:]]
        if key.startswith('high_log'):reference(key,rig)
        holes=source(key)[...,6]>0
        cache(key,lambda i:real_views(rig,i),holes,True)
        print(key,len(holes),round(monotonic()-start,1))
    print('complete')

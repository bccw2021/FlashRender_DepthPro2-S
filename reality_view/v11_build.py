"""Build true causal memories, including frozen V9/V10 on the external drives."""
from time import monotonic
import hashlib
import torch
from v11_common import *
from v11_boxes import model
from v11_detection import decoder
from v11_tracks import Trajectories
from v9_engine import Engine,items,real_views,aligner,models
from v9_tracks import Tracker
from v7_high import Stream7,models as frontnets
from v7_net import network as side_model
from v10_build import wide,source as source10,high_names as previous_names,engine as engine10
from v10_boxes import model as model10


def engine(nets,fit=True):
    tracker=Trajectories(decoder()) if fit else Tracker(decoder())
    return Engine(nets,lags=range(1,13),projector=wide,tracker=tracker)


def high_names():
    return previous_names()+['high_'+r['name'] for r in load('rigs')]


def external(key):
    return key.startswith('high_log') and int(key[8:])>=11


def source(key):
    if external(key):
        with np.load(ROOT/'data'/(key+'.ref.npz')) as a:return a['base']
    return source10(key)


def values(tracks):
    return [np.asarray(row,dtype=float).tolist() for row in tracks]


@torch.inference_mode()
def reference(key,seq,n):
    path=ROOT/'data'/(key+'.ref.npz')
    if path.exists() and path.with_suffix('.json').exists():
        meta=load('data/'+key+'.ref')
        if isinstance(meta,dict) and meta.get('hash')==revision:return
    base=Stream7(front_models,side,None) if external(key) else None
    hbase=None if base else source10(key)
    prev=engine10(nets10)
    original=Engine(nets9)
    records=[]
    tracks=[]
    for i in range(n):
        t,v=seq(i)
        row={}
        poses=[s[3].copy() for s in v if s is not None]
        if base:
            prior=base.render(v[0][:4],[(a[:4],t-a[4]) if a else None for a in v[1:]])
            h,mask=prior['holes'],prior['mask']
            row['base']=np.concatenate([prior['base'],prior['joint'],h[...,None].astype('uint8')*255,
                                        mask[...,None].astype('uint8')*255],-1)
            row['front']=v[0][0]
        else:h=hbase[i,...,6]>0
        a,ids,index,det=prev.step(t,v,h)
        b,_,_,_=original.step(t,v,h)
        assert all(np.array_equal(x,y) for x,y in zip(poses,[s[3] for s in v if s is not None]))
        tracks.append(values(det))
        records.append(dict(**row,ids=np.r_[np.int32(0),index][ids],m10=a['full'].cpu().numpy(),m9=b['full'].cpu().numpy()))
    write(path,**{k:np.stack([a[k] for a in records]) for k in records[0]})
    save('data/'+key+'.ref',dict(hash=revision,tracks=tracks))


@torch.inference_mode()
def cache(key,seq,holes,ablate):
    path=ROOT/'data'/(key+'.npz')
    if path.exists() and path.with_suffix('.json').exists() and load('data/'+key)['hash']==revision:return
    main=engine(nets)
    reduced=engine(nets,False) if ablate else None
    rows=[]
    tracks=[]
    raw=[]
    for i,h in enumerate(holes):
        stamp,v=seq(i)
        poses=[s[3].copy() for s in v if s is not None]
        rgb,z,pred=main.front.step(v)
        masks,fitted=main.tracker.update(pred,v,stamp)
        assert all(np.array_equal(x,y) for x,y in zip(poses,[s[3] for s in v if s is not None]))
        m,ids,index,det=main.step(stamp,v,h,observations=(rgb,z,masks,fitted))
        if reduced is not None:
            plain,labels,idx,pre=reduced.step(stamp,v,h,observations=(rgb,z,masks,main.tracker.unfitted))
            assert np.array_equal(ids,labels) and np.array_equal(index,idx)
            raw.append(values(pre))
            m['nofit']=plain['full']
        rows.append(dict(ids=np.r_[np.int32(0),index][ids],**{k:x.cpu().numpy() for k,x in m.items()}))
        tracks.append(values(det))
    data={k:np.stack([a[k] for a in rows]) for k in rows[0]}
    for mode,x in data.items():
        if mode=='ids':continue
        assert not x[:2,...,3].any() and not ((x[...,3]>0)&~holes).any()
    write(path,**data)
    save('data/'+key,dict(hash=revision,tracks=tracks,nofit=raw))


if __name__=='__main__':
    nets=model(),aligner()
    nets9=models()
    nets10=(model10(),nets[1])
    start=monotonic()
    paths=[WEIGHTS/'votes.safetensors',ROOT/'settings.json',ROOT/'cluster.so',V10/'memory.so',
           Path(__file__),Path(__file__).with_name('v11_tracks.py'),Path(__file__).with_name('v9_tracks.py')]
    revision=hashlib.sha256(b''.join(q.read_bytes() for q in paths)).hexdigest()
    for i,r in enumerate(jobs('train','val','test','confirm','long')):
        a=sensors(r)
        cache(r['id'],lambda j:items(r,a,j),a['hole'],r['split'] not in ('train','val'))
        if r['split'] not in ('train','val'):reference(r['id'],lambda j:items(r,a,j),len(a['hole']))
        if i%25==0:print(i,r['id'],round(monotonic()-start,1))
    print('sim complete')
    front_models=frontnets()
    side=side_model('joint')
    cams={**rigs(),**cameras()}
    for key in high_names():
        rig=cams[key[5:]]
        reference(key,lambda i:real_views(rig,i),len(rig.ts[0]))
        holes=source(key)[...,6]>0
        cache(key,lambda i:real_views(rig,i),holes,True)
        print(key,len(holes),round(monotonic()-start,1))
    print('complete')

"""V6 high camera task, plus two calibrated lateral sensors with predicted depths."""
import ctypes as ct
import time
import torch
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from camera import offset
from v6_common import dataset,read,manifest
from v6_data import W,H,avenue,cross,FOLLOW,predict,depth_model
from v6_engine import Scene,models,inputs,prepare,byte
from v7_project import *

lib=ct.CDLL(str(ROOT/'rig.so'))
lib.lateral.argtypes=[ct.c_float]
lib.lateral.restype=None
for name,origin in [('avenue',avenue),('crossing',cross),('follow',FOLLOW)]:
    fn=getattr(lib,name)
    fn.argtypes=origin.argtypes
    fn.restype=None

BASELINE=.72


def render(r,x,n):
    lib.lateral(float(x))
    images=np.empty((n,H,W,3),'uint8')
    z=np.empty((H,W),'float32')
    labels=np.empty((H,W),'uint8')
    flow=np.empty((H,W,2),'int8')
    for i,im in enumerate(images):
        args=(W,H,r['K'][0],r['seed'],i/20,r['speed'],0.,0.)
        lib.avenue(*args,im,z,labels,flow)
        for vx,c,d,vz,cls in r['cars']:
            if cls==4:lib.crossing(*args,c,vx,d,im,z,labels)
            else:lib.follow(*args,c,vx,d,vz,im,z,labels)
    return images


def scenes():
    return [r for r in dataset('train') if int(r['id'].split('_')[1])<48]+dataset('val')+dataset('test')+manifest('confirm')


def selection(r):
    if r['split'] in ('val','train'):return [2,4,6]
    return list(range(r['frames']))


def raw(r):
    n=max(selection(r))+1
    return [render(r,x,n) for x in (-BASELINE,BASELINE)]


@torch.inference_mode()
def simulate(nets,depth,r,side):
    d=read(r)
    indices=selection(r)
    key=r['id']
    k=r['K']
    if key.split('_')[1]=='000':
        err=np.any(render(r,0.,len(side[0]))!=d['src'][:len(side[0])].numpy(),axis=-1)
        assert err.mean()<.0001,(key,err.mean())
    z=[predict(depth,r,frames) for frames in side]
    dest=offset(1.5,10.)
    poses=[]
    for dx in (-BASELINE,BASELINE):
        p=np.eye(4)
        p[0,3]=dx
        poses.append(p)
    if r['split'] in ('test','confirm'):
        with np.load(V6/'eval'/(key+'.npz')) as ref:pred=ref['v6']
        np.save(ROOT/'media'/(key+'_sources.npy'),np.stack(side))
    else:
        state=Scene()
        pred=[]
        for i in range(max(indices)+1):
            p,_=prepare(nets,inputs(d,slice(i,i+1)),k,state)
            pred.append(byte(nets[-1].stream(p,state)[0])[0].numpy())
    rows=[]
    for i in indices:
        name=f'sim_{key}_{i:02d}'
        main=primary(pred[i],d['z_target'][i].numpy())
        aux=[warp((side[j][i],z[j][i],k,poses[j]),k,dest) for j in range(2)]
        x=encode(main,aux,[0,0,0],True)
        store_pair(name,x,d['target'][i].numpy())
        rows.append(dict(id=name,domain='sim',scene=key,split=r['split'],i=i,group=r['group'],seed=r['seed']))
    return rows


def main():
    nets=models()
    depth=depth_model()
    rows=[]
    jobs=scenes()
    missing=[]
    for r in jobs:
        path=ROOT/'pairs'/(r['id']+'.json')
        if path.exists():rows+=json.loads(path.read_text())
        else:missing.append(r)
    t=time.monotonic()
    print('pending',len(missing))
    with ThreadPoolExecutor(max_workers=4) as pool:
        queue=deque(pool.submit(raw,r) for r in missing[:6])
        for i,r in enumerate(missing):
            side=queue.popleft().result()
            if i+6<len(missing):queue.append(pool.submit(raw,missing[i+6]))
            subset=simulate(nets,depth,r,side)
            save('pairs/'+r['id'],subset)
            rows.extend(subset)
            if i%20==0:print(i+1,r['id'],len(rows),round(time.monotonic()-t,1))
    save('sim',rows)
    print('complete',len(rows))


if __name__=='__main__':main()

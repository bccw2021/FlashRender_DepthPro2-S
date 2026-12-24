"""Render exact vehicle, road marking, light and X/Z speed supervision offline."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import json
import time
import cv2
import numpy as np
from v3_model import ROOT as V3,V2

ROOT=V3.parent/'mid_v4'
PTR=np.ctypeslib.ndpointer
C=ct.c_float
I=ct.c_int
H,W=256,416
render=ct.CDLL(str(ROOT/'labels.so')).avenue
cross=ct.CDLL(str(V3/'crossing.so')).crossing
render.argtypes=[I,I,C,I,C,C,C,C,PTR('uint8'),PTR('float32'),PTR('uint8'),PTR('int8')]
cross.argtypes=[I,I,C,I]+[C]*7+[PTR('uint8'),PTR('float32'),PTR('uint8')]
render.restype=cross.restype=None
cv2.setNumThreads(1)


def build(r):
    path=ROOT/'labels'/(r['id']+'.npz')
    if path.exists():
        with np.load(path) as a:
            assert a['hash'].item()==r['source_sha256'] and a['target_hash'].item()==r['target_sha256']
        return
    out={}
    for key,up,pitch in [('source',0.,0.),('target',1.5,np.deg2rad(10.))]:
        img=np.empty((9,H,W,3),'uint8')
        z=np.empty((H,W),'float32')
        labels=np.zeros((9,H,W),'uint8')
        vel=np.zeros((9,H,W,2),'int8')
        for j,t in enumerate(np.arange(9)/20.):
            args=(W,H,r['K'][0],r['seed'],t,r['speed'],up,pitch)
            render(*args,img[j],z,labels[j],vel[j])
            if 'velocity' in r:
                car=np.empty_like(labels[j])
                cross(*args,r['center'],r['velocity'],r['distance'],img[j],z,car)
                labels[j][car>0]=4
                vel[j][car>0]=[round(r['velocity']*8),0]
        # The instrumented C++ renderer can differ at subpixel box boundaries
        # under FMA. Mark every unequal RGB pixel void in both loss and evaluation.
        if hashlib.sha256(img.tobytes()).hexdigest()!=r[key+'_sha256']:
            from v3_train import scene
            original=scene(r)['src' if key=='source' else 'target'].numpy()
            assert hashlib.sha256(original.tobytes()).hexdigest()==r[key+'_sha256']
            bad=(img!=original).any(-1)
            assert bad.mean()<.0005,(r['id'],key,bad.mean())
            print('void',r['id'],key,int(bad.sum()))
            labels[bad]=255
            vel[bad]=0
        out[key]=labels
        if key=='source':out['velocity']=vel
    with path.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f,**out,hash=r['source_sha256'],target_hash=r['target_sha256'])
    path.with_suffix('.part').replace(path)


if __name__=='__main__':
    rows=json.loads((V3/'cross.json').read_text())+json.loads((V2/'pairs.json').read_text())
    t=time.monotonic()
    with ThreadPoolExecutor(max_workers=7) as pool:
        for i,_ in enumerate(pool.map(build,rows),1):
            if i%100==0 or i==1:print(i,round(time.monotonic()-t,2))
    print('complete',len(rows))

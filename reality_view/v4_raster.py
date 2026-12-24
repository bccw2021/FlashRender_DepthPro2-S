"""Compare every output coordinate and depth against the original projection."""
import ctypes as ct
import time
import json
import numpy as np
import torch
from mesh import raster as serial
from v4_network import ROOT,V3

parallel=ct.CDLL(str(ROOT/'raster.so')).render
parallel.argtypes=serial.argtypes
parallel.restype=None


def compare(name):
    d=torch.load(V3.parent/'mid_v2/clips'/(name+'.pt'),weights_only=True,mmap=True)
    times=np.zeros(2)
    total=0
    for z in d['z'].numpy():
        h,w=z.shape
        views=[]
        for i,fn in enumerate((serial,parallel)):
            uv=np.full((h,w,2),-1.,'float32')
            zt=np.full((h,w),np.inf,'float32')
            start=time.perf_counter()
            fn(w,h,*d['meta']['K'],1.5,np.deg2rad(10.),1.08,z,uv,zt)
            times[i]+=time.perf_counter()-start
            views.append((uv,zt))
        for a,b in zip(*views):
            assert np.array_equal(a,b),(name,total,np.count_nonzero(a!=b))
        total+=1
    print(name,total,times)
    return dict(frames=total,serial_s=times[0],parallel_s=times[1])


if __name__=='__main__':
    rows={k:compare(k) for k in ('city','city832','fresh','sim50504')}
    (ROOT/'mesh_check.json').write_text(json.dumps(rows,indent=2))

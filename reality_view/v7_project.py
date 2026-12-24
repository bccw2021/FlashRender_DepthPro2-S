"""Source-only projective geometry. No metric uses target RGB to select pixels."""
import ctypes as ct
import cv2
from v7_common import *

cv2.setNumThreads(1)
P=np.ctypeslib.ndpointer
project=ct.CDLL(str(ROOT/'project.so')).project7
project.argtypes=[ct.c_int,ct.c_int,P('float32',flags='C_CONTIGUOUS'),P('uint8',flags='C_CONTIGUOUS'),
                  P('float32',flags='C_CONTIGUOUS'),P('uint8',flags='C_CONTIGUOUS')]
project.restype=None


def geometry(k0,c2w,k1,t2w):
    to_rgb=intrinsic(k1)@np.linalg.solve(t2w,c2w)[:3]
    to_rgb[:,:3]=to_rgb[:,:3]@np.linalg.inv(intrinsic(k0))
    return np.ascontiguousarray(to_rgb,dtype='float32')


def warp(sensor,k,pose):
    src,z,ki,p=sensor
    assert src.shape==(H,W,3) and z.shape==(H,W)
    proj=geometry(ki,p,k,pose)
    canvas=np.zeros((H,W,6),'uint8')
    project(W,H,proj,np.ascontiguousarray(src),np.ascontiguousarray(z,'float32'),canvas)
    return canvas


def historical(sensor,k,pose):
    # Delayed primary view. Rotation-only filling is fixed before supervision.
    canvas=warp(sensor,k,pose)
    centered=np.eye(3)
    centered[:2,2]=.5
    M=np.linalg.inv(centered)@geometry(sensor[2],sensor[3],k,pose)[:,:3]@centered
    far=cv2.warpPerspective(sensor[0],M,(W,H),borderMode=cv2.BORDER_REPLICATE)
    missing=canvas[...,4]==0
    canvas[missing,:3]=far[missing]
    return canvas


def sides(rig,c,i):
    t=rig.ts[c][i]
    refs=rig.sources(c,i)
    if any(j is None for a,j in refs):return None
    return [(a,j,int(t-rig.ts[a][j])) for a,j in refs]


def encode(primary,aux,times,high=False):
    # Each view has 6 image-derived channels and relative capture time.
    stack=[]
    for view,gap in zip([primary]+aux,times):
        assert gap>=0
        age=np.full((H,W,1),min(255,round(gap/1e6*2)),'uint8')
        stack.extend([view,age])
    stack.append(np.full((H,W,1),255 if high else 0,'uint8'))
    return np.concatenate(stack,axis=2)


def store_pair(name,x,y):
    folder=ROOT/'pairs'
    # Store targets separately. Only training and scoring may open them.
    for suffix,val in (('x',x),('y',y)):
        fname=folder/(name+'_'+suffix+'.npy')
        with fname.with_suffix('.part').open('wb') as f:np.save(f,val)
        fname.with_suffix('.part').replace(fname)


def primary(rgb,zt):
    a=np.zeros((H,W,6),'uint8')
    a[:,:,:3]=rgb
    ok=np.isfinite(zt)
    a[:,:,3]=(1020./zt).clip(0,255).round().astype('uint8')
    a[:,:,4]=ok*255
    a[:,:,5]=255
    return a

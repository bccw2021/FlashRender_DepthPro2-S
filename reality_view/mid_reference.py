"""Camera template diagnostic for synthetic data only, never used in training."""
import ctypes as ct
import json
import math

import cv2
import numpy as np
import torch

from mid_data import DIR, H, L, STEPS, W

HEIGHTS=np.arange(0,3.01,.25)
ANGLES=np.array([0., 5., 10., 15., 20.])


def signature(video):
    """Contrast-normalized gray correlation, low resolution to tolerate small shape changes."""
    gray=np.stack([cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(104,64),
                                        interpolation=cv2.INTER_AREA) for im in video]).astype('float32')
    gray=gray.reshape(L,-1)
    gray-=gray.mean(1,keepdims=True)
    return gray/np.maximum(np.linalg.norm(gray,axis=1,keepdims=True),1e-6)


def match(templates,video):
    ncc=np.einsum('ahfp,fp->ahf',templates,signature(video)).mean(axis=2)
    a,h=np.unravel_index(np.argmax(ncc),ncc.shape)
    h10=np.argmax(ncc[2])
    return dict(angle=float(ANGLES[a]),height=float(HEIGHTS[h]),
                height_fixed_pitch=float(HEIGHTS[h10]),corr=float(ncc[a,h]),
                target_corr=float(ncc[2,6]),source_corr=float(ncc[0,0]))


def main():
    street=ct.CDLL(str(DIR/'streets.so')).street
    street.argtypes=[ct.c_int,ct.c_int,ct.c_float,ct.c_int]+[ct.c_float]*4+[np.ctypeslib.ndpointer('uint8',flags='C_CONTIGUOUS')]
    street.restype=None
    d=DIR/'templates'
    d.mkdir(exist_ok=True)
    for rec in json.loads((DIR/'pairs.json').read_text()):
        if rec['split']!='test' or rec['domain']!='sim':
            continue
        seed=rec['seed']
        speed=float(np.random.default_rng(seed).uniform(4.,14.))
        focal=rec['K'][0]
        pair=torch.load(DIR/'pairs'/(rec['id']+'.pt'),weights_only=True,mmap=True)
        video=np.empty((L,H,W,3),dtype='uint8')
        templates=[]
        for pitch in ANGLES:
            views=[]
            for height in HEIGHTS:
                for i,t in enumerate(STEPS):
                    street(W,H,focal,seed,t,speed,height,math.radians(pitch),video[i])
                if pitch==0 and height==0:
                    assert np.array_equal(video,pair['src'].numpy())
                if pitch==10 and height==1.5:
                    assert np.array_equal(video,pair['target'].numpy())
                views.append(signature(video))
            templates.append(views)
        templates=np.asarray(templates)
        score=match(templates,pair['target'].numpy())
        assert score['height']==1.5 and score['angle']==10 and score['target_corr']>.999
        np.save(d/(rec['id']+'.npy'),templates)
        print(rec['id'],score,flush=True)


if __name__=='__main__':
    main()

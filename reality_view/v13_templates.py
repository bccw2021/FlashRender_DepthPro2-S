"""Test-only pose retrieval. Templates never feed the diffusion model."""
import numpy as np
from mid_reference import signature
from v13_pairs import OUT,render,load,source

ANGLES=np.arange(0.,20.1,2.5)
HEIGHTS=np.arange(0.,3.01,.25)


def match(templates,x,r):
    sim=np.einsum('ahfp,fp->ahf',templates,signature(x)).mean(2)
    ai,hi=np.unravel_index(np.argmax(sim),sim.shape)
    ah=np.argmax(sim[:,round(r['height_m']*4)])
    hh=np.argmax(sim[round(r['pitch_deg']/2.5),:])
    return dict(height=float(HEIGHTS[hi]),pitch=float(ANGLES[ai]),ncc=float(sim[ai,hi]),
                h_fixed_pitch=float(HEIGHTS[hh]),p_fixed_height=float(ANGLES[ah]))


def build():
    rows=[r for r in load('pairs') if r['split']=='test' and 'view' in r]
    for group in sorted({r['group'] for r in rows}):
        sample=[r for r in rows if r['group']==group]
        r=sample[0]
        templates=[]
        for pitch in ANGLES:
            line=[]
            for h in HEIGHTS:
                rgb,_=render(r['seed'],r['K'][0],r['speed'],h,pitch)
                line.append(signature(rgb))
            templates.append(line)
        templates=np.stack(templates)
        for r in sample:
            ref=match(templates,source(r)['target'].numpy(),r)
            assert ref['height']==r['height_m'] and ref['pitch']==r['pitch_deg'] and ref['ncc']>.999
        np.save(OUT/(group+'_templates.npy'),templates)
        print(group,templates.shape)


if __name__=='__main__':build()

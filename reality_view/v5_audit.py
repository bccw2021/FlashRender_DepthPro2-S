"""Deployment-level vs logit-level vehicle masks for held-out real road points."""
import cv2
import numpy as np
import torch
import json
from v5_engine import Scene,models,inputs,candidates,ROOT
from v4_render import prepare
from v4_network import load,Motion
from v5_regions import regions


@torch.inference_mode()
def run():
    nets=models()
    old=load(Motion(),'motion')
    rows=[]
    files=ROOT/'media'
    for r in json.loads((ROOT/'real.json').read_text()):
        if r['split'] not in ('test','confirm'):continue
        name=r['id']
        d=torch.load(ROOT/'real'/(name+'.pt'),mmap=True,weights_only=True)
        k=r['K']
        a=inputs(d,slice(0,5))
        p=prepare(old,a,k)['motion'][4,0,1::2,1::2].cpu().numpy()
        q=candidates(nets,a,k)[2]['vehicle'][4,1::2,1::2].cpu().numpy()
        src=d['src'][4].numpy()
        measures=dict(name=name,split=r['split'])
        regions_here=regions(name)
        pics=[]
        ref=src.copy()
        for m,c in zip(regions_here,([255,213,67],[240,100,88],[110,179,254])):
            mask=np.repeat(np.repeat(m,2,0),2,1)
            ref[mask]=.36*src[mask]+.64*np.array(c)
        pics.append(ref)
        for key,prob in [('v4',p),('v5',q)]:
            fg=prob>=.5
            measures[key]={k:float(fg[m].mean()) if m.any() else None
                           for k,m in zip(('hit','road','lower'),regions_here)}
            img=src.copy()
            mask=np.repeat(np.repeat(fg,2,0),2,1)
            img[mask]=.50*img[mask]+.50*np.array([43,242,179])
            pics.append(img)
        cv2.imwrite(str(files/(name+'.png')),np.hstack(pics)[:,:,::-1])
        rows.append(measures)
    stats={}
    for split in ('test','confirm'):
        select=[r for r in rows if r['split']==split]
        assert len(select)==12
        stats[split]={k:{m:float(np.mean([v[k][m] for v in select if v[k][m] is not None]))
                       for m in ('hit','road','lower')} for k in ('v4','v5')}
    print(stats)
    (ROOT/'road.json').write_text(json.dumps(dict(rows=rows,stats=stats),indent=2))


if __name__=='__main__':run()

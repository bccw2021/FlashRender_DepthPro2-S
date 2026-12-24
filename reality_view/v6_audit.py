"""Independent road-region probes and the two legacy audit groups."""
import cv2
import json
import torch
import numpy as np
from v6_regions import regions
from v6_common import ROOT,read,realset,manifest
from v6_engine import prepare,models,inputs
import v5_engine as old


@torch.inference_mode()
def audit():
    nets=models()
    base=old.models()
    records=[]
    for r in realset('test')+realset('confirm'):
        name=r['id']
        d=read(r)
        obs=inputs(d,slice(0,5))
        masks=regions(name)
        a=old.candidates(base,obs,r['K'])[2]['vehicle']
        b=prepare(nets,obs,r['K'])[1]['vehicle']
        im=d['src'][4].numpy()
        canvas=im.copy()
        for m,c in zip(masks,([255,211,62],[239,89,70],[112,173,255])):
            mask=np.repeat(np.repeat(m,2,0),2,1)
            canvas[mask]=.35*im[mask]+.65*np.array(c)
        pics=[canvas]
        row=dict(name=name,group='fresh' if name.startswith('trip_') else r['split'])
        for key,q in zip(('v5','v6'),(a,b)):
            fg=q[4,1::2,1::2].cpu().numpy()>=.5
            row[key]={field:float(fg[m].mean()) if m.any() else None
                      for field,m in zip(('hit','road','lower'),masks)}
            img=im.copy()
            mask=np.repeat(np.repeat(fg,2,0),2,1)
            img[mask]=.5*img[mask]+.5*np.array([27,237,148])
            pics.append(img)
        records.append(row)
        assert cv2.imwrite(str(ROOT/'media'/(name+'.png')),np.hstack(pics)[:,:,::-1])
    groups={}
    for g in ('test','confirm','fresh'):
        selected=[r for r in records if r['group']==g]
        assert len(selected)==12
        stats={k:{field:float(np.mean([r[k][field] for r in selected if r[k][field] is not None]))
                  for field in ('hit','road','lower')} for k in ('v5','v6')}
        stats['marked']=sum(r['v6']['hit'] is not None for r in selected)
        print(g,stats)
        groups[g]=stats
    (ROOT/'audit.json').write_text(json.dumps(dict(rows=records,groups=groups),indent=2,allow_nan=False))


if __name__=='__main__':audit()

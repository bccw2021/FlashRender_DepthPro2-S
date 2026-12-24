"""Pre-deployment selection on validation only, without updating weights."""
import json
import ctypes as ct
from collections import defaultdict
import numpy as np
import torch
from v6_common import dataset,read,ROOT
from v6_engine import Scene,TRACKER,front,observations,pair
from v6_metrics import track_metrics


def tracker(path):
    api=ct.CDLL(str(path))
    for name in ('init5','tracks6','free5'):
        func=getattr(api,name)
        original=getattr(TRACKER,name)
        func.restype=original.restype
        func.argtypes=original.argtypes
    return api


@torch.inference_mode()
def main():
    import v6_engine as engine
    net=front()
    old=tracker(ROOT/'tracks_train.so')
    groups=defaultdict(lambda:defaultdict(list))
    for r in dataset('val'):
        if not r['cars']:continue
        d=read(r)
        src,z,pose=observations(d)
        x,_=pair(src,z,pose,r['K'])
        logits,v,inv=net(x)
        for mode,track in [('initial',old),('split',TRACKER),('blend',TRACKER),('raw',TRACKER)]:
            engine.TRACKER=track
            scene=Scene()
            raw=x[:,3:4].clamp_min(.01)
            zinv=dict(raw=raw,blend=.6*raw+.4*inv).get(mode,inv)
            _,ids,rows,_=scene.instances(logits.softmax(1),v,x,z,pose,r['K'],zinv)
            entry=track_metrics(d,dict(ids=ids,tracks=rows))
            for g in (r['group'],'all'):groups[g][mode].append(entry)
    out={}
    for g,group in groups.items():
        out[g]={}
        for mode,rows in group.items():
            s={k:sum(r[k] for r in rows) for k in ('matched','visible','adjacent','switches')}
            s['vx']=float(np.mean([x for r in rows for x in r['vxerr']]))
            s['score']=(s['matched']-2*s['switches'])/s['visible']-.025*s['vx']
            out[g][mode]=s
            print(g,mode,s['matched'],s['visible'],s['switches'],round(s['vx'],3),round(s['score'],4))
    (ROOT/'selection.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':main()

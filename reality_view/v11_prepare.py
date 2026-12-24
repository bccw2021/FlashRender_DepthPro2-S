"""Prepare four external evaluation logs. No training images are added."""
import time
from concurrent.futures import ThreadPoolExecutor
from v10_prepare import metadata,label,cache,depth_model
from v11_common import *


if __name__=='__main__':
    records=[]
    metas=[]
    model=depth_model()
    for j,r in enumerate(load('download')):
        path=ROOT/'raw'/r['log']
        start=time.monotonic()
        while not all((path/k).exists() for k,_ in r['files']):
            if time.monotonic()-start>480:raise TimeoutError(r['log'])
            time.sleep(3)
        meta,tracks,stamps,total=metadata(j+11,r,ROOT)
        metas.append(meta)
        rig=Extra(meta)
        cache(meta,model,ROOT)
        batch=[]
        for n,t in enumerate(stamps):
            # Choose nearest exposure and require a previous image in the same camera.
            ix=[int(abs(ts-t).argmin()) for ts in rig.ts]
            if min(ix)<1 or max(abs(int(ts[i])-t) for ts,i in zip(rig.ts,ix))>28_000_000:continue
            for c,i in enumerate(ix):
                batch.append(dict(key='%s_%03d_%d'%(rig.name,n,c),rig=rig.name,c=c,i=i,n=n,
                                  stamp=t,image=int(rig.ts[c][i]),split=r['split'],group=r['split']))
        assert len(batch)>75 and len({(a['c'],a['i']) for a in batch})==len(batch)
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows=list(pool.map(lambda a:label(a,rig,tracks,total,ROOT),batch))
        records.extend(rows)
        print(rig.name,r['split'],len(rows),sum(a['boxes'] for a in rows),sum(a['moving'] for a in rows))
    summary={}
    for key in sorted({r['group'] for r in records}):
        items=[r for r in records if r['group']==key]
        summary[key]=dict(images=len(items),boxes=sum(a['boxes'] for a in items),moving=sum(a['moving'] for a in items))
    save('rigs',metas)
    save('labels',dict(rows=records,summary=summary))
    print('complete',summary)

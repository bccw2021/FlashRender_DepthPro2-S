"""Offline report and diagnostics at a fixed operating point."""
from collections import Counter
import hashlib
from v10_common import *
from v10_detection import aggregate


def errors():
    out={k:Counter() for k in ['v9','legacy','full']}
    for r in load('labels')['rows']:
        if r['group'] not in ('test','extra'):continue
        gt,boxes=targets(r)
        ids=boxes[:,0].astype(int)
        with np.load(ROOT/'eval'/(r['key']+'.npz')) as pred:
            for k,v in out.items():
                m=pred[k]
                grid=np.bincount((gt*32+m).ravel(),minlength=32*(int(gt.max())+1)).reshape(-1,32)
                occupied=grid[ids,1:]
                covered=occupied*2>=grid[ids].sum(1)[:,None]
                merged=covered.sum(0)>=2
                v.update(objects=len(ids),detections=int(m.max()),combined=int(merged.sum()),
                         affected=int(covered[:,merged].any(1).sum()))
    return out


if __name__=='__main__':
    data={k:load(k) for k in ('media','panels','metrics','checks','sustained','identity')}
    data['metrics']['high']={k:v for k,v in data['metrics'].pop('rows').items() if k.startswith('high_')}
    data['labels']=load('labels')['summary']
    data['oldrun']=load9('sustained')
    stats=load('detection')
    data['detection']=stats['groups']
    data['perlog']={r['name']:{k:aggregate([a for a in v if a['rig']==r['name']]) for k,v in stats['rows'].items()}
                    for r in load('rigs') if r['split'] in ('test','extra')}
    data['merges']=errors()
    save('details',dict(perlog=data['perlog'],merges=data['merges']))
    for k,w in data['checks']['weights'].items():
        assert hashlib.sha256((WEIGHTS/(k+'.safetensors')).read_bytes()).hexdigest()==w['sha256']
    template=Path(__file__).with_name('v10.html').read_text()
    content=template.replace('/*RESULTS*/',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    (ROOT/'index.html').write_text(content)
    print(data['merges'],ROOT/'index.html')

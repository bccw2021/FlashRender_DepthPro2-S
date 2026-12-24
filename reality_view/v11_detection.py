"""Fixed validation search and held-out instance metrics for three decoder paths."""
import ctypes as ct
from functools import partial
import torch
from v11_common import *
from v11_boxes import model,real_input
from v10_boxes import model as prior
from v10_detection import aggregate,score_frame,decoder as decoder10,decode as connected
from v9_detection import summary

cluster=ct.CDLL(str(ROOT/'cluster.so')).instances11
cluster.argtypes=[ct.c_void_p,ct.c_float,ct.c_float,ct.c_void_p,ct.c_void_p,ct.c_void_p]
cluster.restype=ct.c_int


def decode(p,score,radius):
    if p.shape!=(128,208,16):raise ValueError(p.shape)
    p=np.ascontiguousarray(p,dtype=np.float32)
    ids=np.zeros((128,208),'uint8')
    attr=np.zeros((23,11),'float32')
    sizes=np.zeros(23,'int32')
    n=cluster(p.ctypes.data,score,radius,
              ids.ctypes.data,attr.ctypes.data,sizes.ctypes.data)
    return ids,[(j+1,attr[j],int(sizes[j])) for j in range(n)]


def decoder():
    return partial(decode,**load('settings')['chosen'])


def detail(r,p,gt,fn):
    rec,ids=score_frame(r,p,gt,fn)
    labels,boxes=gt
    hist=np.bincount((labels*32+ids).ravel(),minlength=32*(int(labels.max())+1)).reshape(-1,32)
    part=hist[boxes[:,0].astype(int)]
    cover=(part[:,1:]*2>=part.sum(1)[:,None])
    merge=cover.sum(0)>=2
    rec.update(combined=int(merge.sum()),affected=int(cover[:,merge].any(1).sum()))
    return rec,ids


def stats(rows):
    a=aggregate(rows)
    for k in ('combined','affected'):a[k]=sum(r[k] for r in rows)
    a['affected_rate']=a['affected']/max(a['labels'],1)
    return a


def compare(rows):
    maps={m:{(r['key'],p['id']):p for r in rs for p in r['pairs']} for m,rs in rows.items() if m!='plain'}
    common=maps['full'].keys()&maps['v10'].keys()
    shared={m:summary([dict(labels=len(common),found=len(common),pairs=[v[k] for k in sorted(common)])]) for m,v in maps.items()}
    return dict(methods={m:stats(v) for m,v in rows.items()},common=shared)


@torch.inference_mode()
def main():
    cams=cameras()
    net=model()
    val=[]
    for r in load10('labels')['rows']:
        if r['group'] not in ('legacy_val','dev'):continue
        x=real_input(r,cams[r['rig']])
        val.append((r,net(x[None])[0].permute(1,2,0).cpu().numpy(),targets(r)))
    grid=[]
    for threshold in (-.8,-.2,.4,1.,1.6):
        for radius in (.36,.48,.60,.75,.92):
            cfg=dict(score=threshold,radius=radius)
            rows=[detail(*s,partial(decode,**cfg))[0] for s in val]
            groups={k:stats([r for r in rows if r['group']==k]) for k in ('legacy_val','dev')}
            value=np.mean([d['f1']+.12*d['fg_iou']-.08*d['affected_rate'] for d in groups.values()])
            grid.append(dict(settings=cfg,value=float(value),groups=groups))
    chosen=max(grid,key=lambda a:a['value'])['settings']
    save('settings',dict(chosen=chosen,grid=grid))
    print('frozen settings',chosen)
    oldnet=prior()
    fns=dict(v10=decoder10(),plain=partial(connected,score=chosen['score'],boundary=99.),full=decoder())
    data={k:[] for k in fns}
    for r in evaluation_rows():
        x=real_input(r,cams[r['rig']])
        gt=targets(r)
        p=net(x[None])[0].permute(1,2,0).cpu().numpy()
        q=oldnet(x[None])[0].permute(1,2,0).cpu().numpy()
        masks={}
        for k,fn in fns.items():
            rec,masks[k]=detail(r,q if k=='v10' else p,gt,fn)
            data[k].append(rec)
        write(ROOT/'eval'/(r['key']+'.npz'),**masks)
    groups={}
    for g,names in [('external',('external',)),('prior',('test','extra')),('legacy',('legacy_test',))]:
        groups[g]=compare({k:[r for r in v if r['group'] in names] for k,v in data.items()})
        for k,s in groups[g]['methods'].items():print(g,k,s['matches'],s['precision'],s['affected'])
    assert groups['prior']['methods']['v10']['matches']==load10('detection')['groups']['new']['methods']['full']['matches']
    perlog={n:compare({k:[r for r in v if r['rig']==n] for k,v in data.items()}) for n in sorted({r['rig'] for r in data['full']})}
    save('detection',dict(groups=groups,rows=data,logs=perlog))
    print('complete')


if __name__=='__main__':main()

"""Evaluate world-space tracks on front-camera labels without using labels in inference."""
from collections import Counter
from v11_common import *
from v9_identity import match,compare


def errors(row,lab,pose):
    R=pose[:3,:3].T
    x=R@(row[1:4]-pose[:3,3])
    v=(R@row[4:7])[[0,2]]
    f=(R@row[10:13])[[0,2]]
    angle=np.degrees(np.arccos(np.clip(f@lab[9:11]/max(np.linalg.norm(f),1e-7),-1.,1.)))
    return dict(center=float(np.linalg.norm(x-lab[1:4])),yaw=float(angle),
                velocity=float(np.linalg.norm(v-lab[7:9])) if lab[11] else None,
                moving=bool(lab[11] and np.linalg.norm(lab[7:9])>1))


def analyze(name,rig,rows):
    key='high_'+name
    path=ROOT/'data'/(key+'.ref.npz')
    prior=load('data/'+key+'.ref')['tracks']
    with np.load(path) as a:a10=a['ids']
    with np.load(ROOT/'data'/(key+'.npz')) as a:a11=a['ids']
    state=load('data/'+key)
    labels=[(r,targets(r)) for r in rows]
    out={}
    for mode,ids,history in [('v10',a10,prior),('full',a11,state['tracks']),('nofit',a11,state['nofit'])]:
        seq=[]
        metrics={}
        for r,(gt,boxes) in labels:
            i=r['i']
            seq.append((gt,ids[i]))
            _,pairs=match(gt,ids[i])
            track={int(a[0]):np.array(a) for a in history[i]}
            for lab in boxes:
                j=int(lab[0])
                if j in pairs:
                    metrics[r['key']+'_'+str(j)]=errors(track[pairs[j]],lab,rig.poses[0][i])
        out[mode]=dict(identity=compare(seq),values=metrics)
    assert out['full']['values'].keys()==out['nofit']['values'].keys()
    return out


def summarize(rows):
    keys=('v10','nofit','full')
    data={k:{i:x for d in rows for i,x in d[k]['values'].items()} for k in keys}
    common=sorted(data['v10'].keys()&data['full'].keys())
    def mean(a):return float(np.mean(a)) if a else None
    def stats(method,selected):
        a=[data[method][key] for key in selected]
        v=[q['velocity'] for q in a if q['moving']]
        return dict(n=len(a),moving=len(v),moving_epe=mean(v),
                    **{k:mean([q[k] for q in a if q[k]!=None]) for k in ('velocity','center','yaw')})
    return dict(identity={k:dict(sum((Counter(d[k]['identity']) for d in rows),Counter())) for k in keys},
                common={k:stats(k,common) for k in keys},
                all={k:stats(k,data[k]) for k in keys})


def run():
    cams=cameras()
    labels=evaluation_rows()
    bylog={}
    groups={'external':[],'prior':[],'legacy':[]}
    for name in sorted({r['rig'] for r in labels}):
        rows=sorted([r for r in labels if r['rig']==name and r['c']==0],key=lambda r:r['n'])
        group='legacy' if name=='av2' else ('external' if rows[0]['group']=='external' else 'prior')
        bylog[name]=analyze(name,cams[name],rows)
        groups[group].append(bylog[name])
    metrics={k:summarize(v) for k,v in groups.items()}
    save('trajectory',dict(groups=metrics,rows=bylog))
    print('external',metrics['external'])


if __name__=='__main__':run()

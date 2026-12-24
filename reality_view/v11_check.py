"""Checks on the saved outputs, input immutability, splits and replay timing."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import cv2
from safetensors import safe_open
from v11_common import *
from v11_detection import compare
from v11_evaluate import inputs,score,summarize
from v9_check import digest,movie
from v9_tracks import Tracker
from v11_trajectory import summarize as trajectory_summary

cv2.setNumThreads(1)


def regression():
    # First heading is backward. The second has low confidence and triggers the
    # fallback to camera forward, which gets flipped for track continuity.
    pose=np.eye(4)
    tracker=Tracker(lambda a:(np.ones((1,1),'uint8'),[(1,a,24)]))
    for i,heading in enumerate([-1.,0.]):
        vec=np.array([1.,0.,0.,10.,4.,2.,1.5,0.,0.,0.,heading])
        t=i*50000000
        views=[(None,None,None,pose,t)]
        _,tracks=tracker.update([vec],views,t)
        assert tracks[1]['age']==i+1 and tracks[1]['f'][2]<0
        assert np.array_equal(pose,np.eye(4))


def training():
    regression()
    external=load('rigs')
    used={m['log'] for m in load10('rigs')}|{AV.name}
    assert len({r['log'] for r in external}-used)==len(external)==4
    assert all(len(c['ts'])==84 for r in external for c in r['cams'])
    assert all(r['group']=='external' for r in load('labels')['rows'])
    train={r['id'] for r in jobs('train')}
    labels={r['key']:r for r in load10('labels')['rows']}
    result={}
    for k,n in [('votes',2400),('detail',1728)]:
        trace=[json.loads(s) for s in (WEIGHTS/(k+'.jsonl')).read_text().splitlines()]
        assert [s['step'] for s in trace]==list(range(1,n+1))
        for s in trace:
            assert np.isfinite(s['loss'])
            if k=='detail':assert s['scene'] in train and 0<=s['first']<=2
            else:
                a=s['keys']
                assert len(a)==8 and np.isfinite(s['consistency'])
                for group,keys in [('legacy_train',a[:3]),('train',a[3:6])]:
                    q=[labels[x] for x in keys]
                    assert len({(r['rig'],r['c']) for r in q})==1
                    assert all(r['group']==group for r in q) and np.all(np.diff([r['n'] for r in q])==1)
                assert all(key.rsplit('_',1)[0] in train for key in a[6:])
        best=min([s for s in trace if 'val' in s],key=lambda s:s['val']['score'])
        path=WEIGHTS/(k+'.safetensors')
        with safe_open(path,framework='np') as f:
            assert int(f.metadata()['step'])==best['step']
            params=[f.get_tensor(t) for t in f.keys()]
            assert all(np.isfinite(v).all() for v in params)
        result[k]=dict(steps=n,best=best['step'],params=sum(v.size for v in params),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    cfg=load('settings')
    assert max(cfg['grid'],key=lambda s:s['value'])['settings']==cfg['chosen']
    det=load('detection')
    for group,keys in [('external',('external',)),('prior',('test','extra')),('legacy',('legacy_test',))]:
        data={k:[r for r in v if r['group'] in keys] for k,v in det['rows'].items()}
        assert compare(data)==det['groups'][group]
        traj=load('trajectory')
        rigs=sorted({r['rig'] for r in evaluation_rows() if r['group'] in keys})
        assert trajectory_summary([traj['rows'][name] for name in rigs])==traj['groups'][group]
    return result


def verify(item):
    key=item['key']
    r=records[key]
    base,mem=inputs(key)
    h=base[...,6]>0
    tracks=load('data/'+key)
    assert len(h)==r['frames']==item['n']==len(tracks['tracks'])==len(tracks['nofit'])
    assert tracks['hash']==load('data/'+key+'.ref')['hash']
    for a,b in zip(tracks['tracks'],tracks['nofit']):
        assert len(a)==len(b)
        for t,u in zip(a,b):
            assert t[0]==u[0] and np.linalg.norm(np.subtract(t[1:4],u[1:4]))<.901
    with np.load(ROOT/'eval'/(key+'.npz')) as a:y=dict(a)
    for k,m in mem.items():
        ok=m[...,3]>0
        assert not ok[:2].any() and not (ok&~h).any()
        assert not ((m[...,6]>0)&~ok).any() and set(np.unique(m[...,3]))<={0,102,153,204,255}
        locked=(base[...,7]==0)&~ok
        assert np.array_equal(base[...,:3][locked],y[k][locked])
        if k=='full':assert np.array_equal(y['nodetail'][locked],y[k][locked])
    assert dict(split=item['group'],**score(key,base,mem,y))==r
    # Same front holes and side pixels throughout. Count gains and losses
    # separately so a small net change cannot hide a different set of pixels.
    side=base[...,7]>0
    assert not (side & ~h).any()
    before,plain,after=[side|(mem[k][...,3]>0) for k in ('v10','nofit','full')]
    counts=dict(holes=int(h.sum()),v10=int(before.sum()),nofit=int(plain.sum()),full=int(after.sum()),
                gained=int((after&~before).sum()),lost=int((before&~after).sum()),
                fit_gained=int((after&~plain).sum()),fit_lost=int((plain&~after).sum()))
    assert counts['full']==counts['v10']+counts['gained']-counts['lost']==counts['nofit']+counts['fit_gained']-counts['fit_lost']
    assert counts['full']==r['v11cover'] and counts['v10']==r['v10cover']
    return counts

def media(item):
    key=str(ROOT/'media'/item['key'])
    cols=item['cols']
    height=(len(item['ids'])+cols-1)//cols
    for k in item['fields']:assert cv2.imread(key+'.'+k+'.jpg').shape[:2]==(height*H,cols*W)
    movie(key+'.v11.mp4',(H,W),item['n'])
    movie(key+'.compare.mp4',(2*(H+26),3*W),item['n'])
    return len(item['fields'])


if __name__=='__main__':
    info=dict(weights=training())
    print(info)
    stats=load('metrics')
    records=stats['rows']
    items=load('media')
    assert len(items)==len(records)==len({r['key'] for r in items})==102
    for k,v in stats['groups'].items():assert v==summarize([r for r in records.values() if r['split']==k])
    with ThreadPoolExecutor(max_workers=3) as pool:
        coverage={r['key']:counts for r,counts in zip(items,pool.map(verify,items))}
        info['coverage']={}
        for split in stats['groups']:
            rows=[v for key,v in coverage.items() if records[key]['split']==split]
            info['coverage'][split]={k:sum(r[k] for r in rows) for k in rows[0]}
        info['external']={k:v for k,v in coverage.items() if records[k]['split']=='external'}
        info['frames']=sum(a['n'] for a in items)
        print('verified',info['frames'])
        info['sheets']=sum(pool.map(media,items))
        info['videos']=2*len(items)+1
    for p in load('panels'):assert cv2.imread(str(ROOT/'media'/(p['key']+'.jpg'))).shape[:2]==(H,3*W)
    with np.load(ROOT/'eval/stream.npz') as a:assert digest(a['rgb'])==load('sustained')['sha256']
    movie(ROOT/'media/high_av2.fast.mp4',(H,W),load('sustained')['n'])
    save('checks',info)
    print('complete',info)

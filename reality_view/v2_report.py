"""Offline measured report for the independent dual-camera and road experiments."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from mid_report import measure,encode_mp4,summary
from mid_reference import match
from v2_data import ROOT
from v2_infer import cases

cv2.setNumThreads(2)
METHODS=['raw','v1','hard','analytic','warm','ablated','v2']


def save_sprite(path,frames):
    t,h,w=frames.shape[:3]
    cols={9:3,17:5,33:6,81:9}[t]
    rows=(t+cols-1)//cols
    scale=min(1,416/w)
    h,w=round(h*scale),round(w*scale)
    grid=np.zeros((rows,h,cols,w,3),'uint8')
    for i,image in enumerate(frames):
        grid[i//cols,:,i%cols]=cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
    assert cv2.imwrite(str(path),grid.reshape(rows*h,cols*w,3)[:,:,::-1],[cv2.IMWRITE_WEBP_QUALITY,89])
    return [cols,rows,w,h]


def comparison(name,frames,sim):
    def labeled(frame,label):
        banner=np.full((26,frame.shape[1],3),(16,36,49),'uint8')
        cv2.putText(banner,label,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.48,(229,243,242),1,cv2.LINE_AA)
        return np.vstack([banner,frame])
    src,ref,base,final=frames
    label='Independent elevated camera' if sim else 'Projection / gray = unavailable'
    output=[]
    for i,items in enumerate(zip(src,ref,base,final)):
        cols=[labeled(im,k) for im,k in zip(items,[f'{name} / front / {i/20:.2f} s',label,
                                                   'V1 / projection + FlashRender','V2 / protected RGB + learned fill'])]
        output.append(np.vstack([np.hstack(cols[:2]),np.hstack(cols[2:])]))
    return np.stack(output)


def accuracy(pred,ref,m):
    if not m.any():return None
    return float(np.abs(pred[m].astype('int16')-ref[m]).mean())


def temporal(pred,ref,valid):
    errors=pred.astype('int16')-ref
    joints=valid[1:]&valid[:-1]
    diff=np.abs(np.diff(errors,axis=0))
    return float(diff[joints].mean()) if joints.any() else None


def measurements(a,r,n):
    sim=r['domain']=='sim'
    mask=a['valid']
    stats={}
    if sim:
        ref=a['target']
        occl=a['occluded']
        missing=~mask
        template=np.load(ROOT/'templates'/(r['id']+'.npy')) if n==9 else None
        assert missing.any() and (occl & missing).any()
        for k in METHODS:
            pred=a[k]
            v=measure(pred,ref,np.ones_like(mask))
            v.update(hole=accuracy(pred,ref,missing),visible=accuracy(pred,ref,mask),
                     occ=accuracy(pred,ref,occl),occ_hole=accuracy(pred,ref,occl&missing),
                     hole_motion=temporal(pred,ref,missing),occ_fraction=float(occl.mean()))
            if n>=17:
                v['first9']=accuracy(pred[:9],ref[:9],missing[:9])
                v['last9']=accuracy(pred[-9:],ref[-9:],missing[-9:])
                v['worst_hole']=max(accuracy(p,q,m) for p,q,m in zip(pred,ref,missing))
            if template is not None:
                v.update(match(template,pred))
                v.update(height_err=abs(v['height']-1.5),pitch_err=abs(v['angle']-10),
                         exact=int(v['height']==1.5 and v['angle']==10.))
            stats[k]=v
    for k in ['raw','v1','v2','analytic']:
        v=stats.setdefault(k,{})
        # Changes inside consecutive unsupported regions are not a quality score on real RGB.
        joints=(~mask[1:])&(~mask[:-1])
        dif=np.abs(np.diff(a[k].astype('int16'),axis=0))
        v['change']=float(dif[joints].mean())
        v['worst_change']=max(float(x[m].mean()) for x,m in zip(dif,joints) if m.any())
    return stats


def render_case(root,r,t,redo=False):
    key=r['id']+'_'+str(t)
    folder=root/'output'
    out=root/'media'
    meta=json.loads((folder/(key+'.json')).read_text())
    cache=out/(key+'.json')
    if not redo and cache.exists():
        done=json.loads(cache.read_text())
        if done['meta']==meta:return done
    with np.load(folder/(key+'.npz')) as archive:a=dict(archive)
    assert hashlib.sha256(a['source'].tobytes()).hexdigest()==meta['source_hash']
    mask=a['valid']
    sim=r['domain']=='sim'
    if sim and t==9:
        assert hashlib.sha256(a['target'].tobytes()).hexdigest()==r['target_sha256']
    assert np.array_equal(a['v2'][mask],a['warp'][mask])
    assert np.array_equal(a['v1'][~mask],a['raw'][~mask])
    scores=measurements(a,r,t)
    # Orange means unprojected. Purple is the geometric disocclusion subset.
    a['projection']=np.where(mask[:,:,:,None],a['warp'],np.uint8(127))
    a['zones']=a['v2'].copy()
    a['zones'][~mask]=(.42*a['zones'][~mask]+.58*np.array([251,162,28])).astype('uint8')
    if sim:
        oc=a['occluded']
        a['zones'][oc]=(.35*a['v2'][oc]+.65*np.array([203,102,255])).astype('uint8')
    ref=a['target'] if sim else a['projection']
    keys=['source','projection','v1','v2','raw','zones','analytic']
    if sim:keys+=['target','warm','ablated']
    for k in keys:
        grid=save_sprite(out/f'{key}_{k}.webp',a[k])
    encode_mp4(out/f'{key}.mp4',a['v2'],20)
    compare=comparison(r['id'],(a['source'],ref,a['v1'],a['v2']),sim)
    encode_mp4(out/f'{key}_compare.mp4',compare,10 if t>9 else 4)
    if key in ['city832_81','fresh_81','avenue_0000_9','sim50504_81']:
        i=t//2
        images=[a['source'][i],a['v1'][i],a['v2'][i]]
        assert cv2.imwrite(str(out/f'{key}_still.jpg'),np.hstack(images)[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])
        assert cv2.imwrite(str(out/f'{key}_grid.jpg'),compare[i,:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])
    data=dict(meta=meta,stats=scores,grid=grid,keys=keys,
              protected=int(mask.sum()),n_pixels=mask.size,light=r.get('light','road'))
    cache.write_text(json.dumps(data,allow_nan=False))
    return data


def document(root,table):
    short=[k for k in table if k.startswith('avenue_')]
    assert len(short)==16
    totals={v:summary([table[k]['stats'][v] for k in short]) for v in METHODS}
    aggregate={}
    # Same source prefixes with different total denoising windows. Noise shape also changes.
    prefixes={}
    for scene in ['city','sim50504']:
        with np.load(root/'output'/f'{scene}_81.npz') as large:
            for length in [17,33]:
                key=f'{scene}_{length}'
                with np.load(root/'output'/f'{key}.npz') as small:
                    assert np.array_equal(large['source'][:length],small['source'])
                    assert np.array_equal(large['valid'][:length],small['valid'])
                    prefixes[key]={k:accuracy(large[k][:length],small[k],~small['valid']) for k in ['v1','v2']}
    for key in ['hole','occ','occ_hole','ssim','mae','hole_motion','edge_f1']:
        pairs=np.array([[table[n]['stats'][v][key] for v in ['v1','v2']] for n in short])
        changes=pairs[:,1]-pairs[:,0]
        rng=np.random.default_rng(197)
        boot=rng.choice(changes,(10000,len(changes))).mean(1)
        aggregate[key]=dict(wins=int((changes*(1 if key in ['ssim','edge_f1'] else -1)>0).sum()),
                            diff=float(changes.mean()),interval=np.percentile(boot,[2.5,97.5]).tolist())
    history={}
    for stage in ('warm','render'):
        events=[json.loads(line) for line in (root/(stage+'.jsonl')).read_text().splitlines()]
        train=[r for r in events if r['event']=='train']
        history[stage]=dict(val=[r for r in events if r['event']=='val'],steps=len(train),
                            seconds=train[-1]['elapsed'],peak=max(r['GiB'] for r in train))
    body=dict(cases=table,totals=totals,changes=aggregate,history=history,prefixes=prefixes)
    payload=json.dumps(body,ensure_ascii=False,allow_nan=False)
    (root/'metrics.json').write_text(payload)
    rows=[]
    for name,a in table.items():
        m=a['meta']
        for v,stats in a['stats'].items():
            data=dict(clip=name,domain=m['domain'],frames=m['frames'],variant=v,
                      projection_support=m['support'],**stats)
            if v in m.get('hidden',{}):data['artificial_holdout_mae']=m['hidden'][v]
            if v=='raw' and 'hidden' in m:data['artificial_holdout_mae']=m['hidden']['render']
            rows.append(data)
    with (root/'metrics.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    template=Path(__file__).with_name('v2.html').read_text()
    (root/'index.html').write_text(template.replace('@@DATA@@',payload))
    print('complete',root/'index.html')
    for k,v in totals.items():
        print(k,{s:round(v[s],4) for s in ['hole','mae','edge_f1','ssim','occ','hole_motion','exact','height_err']})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='holes')
    p.add_argument('--ready',action='store_true')
    p.add_argument('--redo',action='store_true')
    args=p.parse_args()
    root=ROOT/'runs'/args.run
    (root/'media').mkdir(exist_ok=True,parents=True)
    table={}
    pending=[]
    for rec,n in cases():
        key=f"{rec['id']}_{n}"
        if args.ready and not (root/'output'/f'{key}.json').exists():
            pending.append(key)
            continue
        table[key]=render_case(root,rec,n,args.redo)
        print(key,'ok',flush=True)
    if pending:print('pending',pending)
    else:document(root,table)


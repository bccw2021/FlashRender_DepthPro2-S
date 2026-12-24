"""Measure raw outputs and make offline, frame-synchronized previews."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from mid_report import measure,encode_mp4
from mid_reference import match
from v12_vision import OUT,ROOT,MID,read,save,dataset,sha,WEIGHTS

MEDIA=OUT/'media'
KEYS=['base','image','v1','swap','fuse','mean','shift','full']
PAIRS=[('base','image'),('v1','swap'),('v1','fuse'),('swap','full'),('mean','full'),('shift','full'),('fuse','full'),('v1','full'),('base','full')]


def load(k):
    return json.loads((OUT/(k+'.json')).read_text())


def sprite(name,key,rgb):
    n,h,w,c=rgb.shape
    cols=9 if n==81 else 3
    sheet=rgb.reshape(n//cols,cols,h,w,c).transpose(0,2,1,3,4).reshape(n//cols*h,cols*w,c)
    assert cv2.imwrite(str(MEDIA/(name+'_'+key+'.jpg')),sheet[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,95])


def l1(a,b):
    return float(np.abs(a.astype(np.float32)-b).mean())


def reel(name,items,fps):
    def strip(rgb,label):
        banner=np.empty((len(rgb),34,rgb.shape[2],3),np.uint8)
        banner[:]=(15,32,40)
        for row in banner:
            cv2.putText(row,label,(10,23),cv2.FONT_HERSHEY_SIMPLEX,.56,(220,242,237),1,cv2.LINE_AA)
        return np.concatenate((banner,rgb),1)
    frames=np.concatenate([strip(rgb,label) for label,rgb in items],2)
    encode_mp4(MEDIA/(name+'_compare.mp4'),frames,fps)
    assert cv2.imwrite(str(MEDIA/(name+'_preview.png')),frames[len(frames)//2,:,:,::-1])


def fresh():
    d=read(OUT/'fresh.pt')
    cfg=load('fresh')
    orig=read(ROOT/'mid_v2/priors/fresh_81.pt')
    assert cfg['frames']==81 and cfg['source_sha256']==orig['meta']['source']==d['meta']['source_sha256']
    assert cfg['group'] not in {r['group'] for r in dataset()}
    assert cfg['seed']==orig['meta']['seed'] and cfg['steps']==orig['meta']['nfe'] and cfg['prompt']==orig['meta']['prompt']
    assert orig['meta']['weights']==load('train')['geo']
    assert cfg['blocks']==sha(WEIGHTS/'blocks.safetensors') and cfg['vision']==sha(WEIGHTS/'vision.safetensors')
    src=d['src'].numpy()
    rgb=np.load(OUT/'fresh.npy')
    old=orig['raw'].numpy()
    for key,a in [('source',src),('v1',old),('full',rgb)]:sprite('fresh',key,a)
    reel('fresh',[('Front camera',src),('V1  /  CLIP + geometry',old),('V12  /  DepthPro2-S + FlashRender',rgb)],20)
    return {k:cfg[k] for k in ['frames','clip_loaded','t5_loaded','extraction_seconds','render_seconds','GiB','support']}


def scene(r):
    name=r['id']
    meta=load('eval/'+name)
    assert meta['blocks']==load('train')['sha256'] and meta['vision']==load('vision')['sha256']
    with np.load(OUT/'eval'/(name+'.npz')) as f:
        assert set(f.files)==set(KEYS)
        images={k:f[k] for k in KEYS}
    d=read(MID/'pairs'/(name+'.pt'))
    assert d['meta']==r
    sim=r['domain']=='sim'
    src=d['src'].numpy()
    tgt=d['target'].numpy()
    mask=d['z_target'].isfinite().numpy()
    valid=np.ones_like(mask) if sim else mask
    templates=np.load(MID/'templates'/(name+'.npy')) if sim else None
    sprite(name,'source',src)
    sprite(name,'target',tgt)
    scores={}
    for key,a in images.items():
        assert a.shape==tgt.shape and a.dtype==np.uint8
        sprite(name,key,a)
        m=measure(a,tgt,valid)
        m['latent']=meta['latent'][key]
        if sim:
            m['hole_mae']=l1(a[~mask],tgt[~mask])
            m.update(match(templates,a))
        scores[key]=m
    if name in ('city','highway','night','sim_000'):
        reel(name,[('Front camera',src),('V1  /  CLIP + geometry',images['v1']),
                   ('V12  /  DepthPro2-S + FlashRender',images['full']),
                   ('Target camera' if sim else 'Depth warp  /  masked proxy',tgt)],5)
    changes={a+'_'+b:l1(images[a],images[b]) for a,b in PAIRS}
    return dict(id=name,domain=r['domain'],scores=scores,effect=changes,support=float(mask.mean()))


def summary(rows):
    means={k:{m:float(np.mean([r['scores'][k][m] for r in rows])) for m in rows[0]['scores'][k]} for k in KEYS}
    pairs={}
    for a,b in PAIRS:
        tag=a+'_'+b
        errors=np.array([r['scores'][b]['mae']-r['scores'][a]['mae'] for r in rows])
        pairs[tag]=dict(delta=float(errors.mean()),relative=float(errors.mean()/means[a]['mae']*100),
                        wins=int((errors<0).sum()),effect=float(np.mean([r['effect'][tag] for r in rows])))
    return dict(n=len(rows),mean=means,pairs=pairs)


def report():
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(scene,[r for r in dataset() if r['split']=='test']))
    stats={d:summary([r for r in rows if r['domain']==d]) for d in ('sim','road')}
    x=dict(rows=rows,stats=stats,fresh=fresh(),vision=load('vision'),train=load('train'))
    save('metrics',x)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['id','domain','variant',*stats['sim']['mean']['base']])
        writer.writeheader()
        for r in rows:
            for k,v in r['scores'].items():
                writer.writerow(dict(id=r['id'],domain=r['domain'],variant=k,**v))
    for d,s in stats.items():
        for k,v in s['mean'].items():
            print(d,k,' '.join(f'{m}={v[m]:.5f}' for m in ['mae','edge_f1','ssim','delta_mae','latent','height_fixed_pitch','hole_mae'] if m in v))
    x['train'].pop('steps')
    template=Path(__file__).with_name('v12.html').read_text()
    (OUT/'index.html').write_text(template.replace('__METRICS__',json.dumps(x,allow_nan=False)))


if __name__=='__main__':report()

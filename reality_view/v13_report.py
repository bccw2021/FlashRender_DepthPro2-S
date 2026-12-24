"""Generate synchronized offline previews and scores from raw generated arrays."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import numpy as np
import cv2
from mid_report import measure,encode_mp4
from v12_vision import OUT as OLD,read,sha
from v13_pairs import OUT,load,save,source,VIEWS,sha_rgb
from v13_evaluate import MAIN,EXTRA,variants,check_links
from v13_templates import match

MEDIA=OUT/'media'
cv2.setNumThreads(1)


def sprite(name,k,x):
    n,h,w,c=x.shape
    side=int(n**.5)
    assert side*side==n and (h,w,c)==(256,416,3)
    sheet=x.reshape(side,side,h,w,c).transpose(0,2,1,3,4).reshape(side*h,side*w,c)
    assert cv2.imwrite(str(MEDIA/f'{name}_{k}.jpg'),sheet[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,94])


def compare(name,pairs,fps):
    def titled(label,x):
        h=np.empty((len(x),34,x.shape[2],3),'uint8')
        h[:]=(13,32,43)
        for row in h:cv2.putText(row,label,(11,23),cv2.FONT_HERSHEY_SIMPLEX,.56,(218,252,234),1,cv2.LINE_AA)
        return np.concatenate((h,x),axis=1)
    rgb=np.concatenate([titled(label,x) for label,x in pairs],2)
    assert cv2.imwrite(str(MEDIA/(name+'.png')),rgb[len(rgb)//2,:,:,::-1])
    encode_mp4(MEDIA/(name+'.mp4'),rgb,fps)


def mask_mae(error,mask):
    assert mask.any()
    return float(np.abs(error[mask]).mean())


def group(r):
    if 'view' in r:return 'multi'
    return 'road' if r['domain']=='road' else 'legacy'


def record(r):
    name=r['id']
    info=load('eval/'+name)
    path=OUT/'eval'/(name+'.npz')
    assert info['config']==load('eval/config') and sha(path)==info['digest']
    with np.load(path) as f:
        assert set(f.files)==set(variants(r))
        out={k:f[k] for k in f.files}
    d=source(r)
    src,tgt=d['src'].numpy(),d['target'].numpy()
    assert sha_rgb(src)==r['source_sha256'] and sha_rgb(tgt)==r['target_sha256']
    support=d['z_target'].isfinite().numpy()
    mask=support if r['domain']=='road' else np.ones_like(support)
    edges=[]
    for x,m in zip(tgt,mask):
        gray=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
        canny=cv2.Canny(cv2.GaussianBlur(gray,(3,3),.8),40,100,L2gradient=True)
        edges.append((cv2.dilate(canny,np.ones((5,5),'uint8'))>0)&(cv2.erode(m.astype('uint8'),np.ones((7,7),'uint8'))>0))
    edges=np.stack(edges)
    scores={}
    if 'view' in r:
        bank=np.load(OUT/(r['group']+'_templates.npy'),mmap_mode='r')
        visible=d['visible'].numpy()
        hidden=d['hidden'].numpy()
    for key,a in out.items():
        assert a.shape==tgt.shape and a.dtype==np.uint8
        err=a.astype(np.float32)-tgt
        m=measure(a,tgt,mask)
        m['boundary']=mask_mae(err,edges)
        if 'view' in r:
            m.update(match(bank,a,r))
            m.update(visible=mask_mae(err,visible),occluded=mask_mae(err,hidden),
                     visible_dt=mask_mae(np.diff(err,axis=0),visible[1:]&visible[:-1]),
                     h_error=abs(m['h_fixed_pitch']-r['height_m']),
                     p_error=abs(m['p_fixed_height']-r['pitch_deg']))
        scores[key]=m
        sprite(name,key,a)
    sprite(name,'source',src)
    sprite(name,'target',tgt)
    if name in ('city','cam09_mid','sim_000'):
        compare(name,[('V12 / 4 steps',out['v12']),('V13 / 4 steps',out['v13']),
                      ('V13 / distilled 1 step',out['student']),
                      ('Warp / partial proxy' if r['domain']=='road' else 'Target camera',tgt)],5)
    return dict(id=name,group=r['group'],dataset=group(r),view=r.get('view','mid'),
                support=float(support.mean()),scores=scores,timing=info['timing'])


def aggregate(rows,keys=MAIN):
    scores={}
    for k in keys:
        scores[k]={metric:float(np.mean([r['scores'][k][metric] for r in rows]))
                   for metric in rows[0]['scores'][k]}
    return dict(n=len(rows),scores=scores)


def response(rows):
    result={}
    for key in MAIN:
        per=[]
        for g in sorted({r['group'] for r in rows}):
            p={r['view']:r['scores'][key] for r in rows if r['group']==g}
            per.append(dict(group=g,height=p['high']['h_fixed_pitch']-p['low']['h_fixed_pitch'],
                            pitch=p['steep']['p_fixed_height']-p['flat']['p_fixed_height']))
        result[key]=dict(per=per,height=float(np.mean([x['height'] for x in per])),
                         pitch=float(np.mean([x['pitch'] for x in per])))
    return result


def fresh():
    info=load('fresh')
    d=read(OLD/'fresh.pt')
    assert info['config']==load('eval/config') and info['source']==d['meta']['source_sha256']
    x={k:np.load(OUT/('fresh_'+k+'.npy')) for k in ['v13','student','cold','warm']}
    x.update(source=d['src'].numpy(),v12=np.load(OLD/'fresh.npy'))
    for k,a in x.items():sprite('fresh',k,a)
    compare('fresh_compare',[('Front camera',x['source']),('V12 / 4 steps',x['v12']),
                             ('V13 / 4 steps',x['v13']),('V13 / distilled 1 step',x['student'])],20)
    compare('window_compare',[('Front camera',x['source']),('Cold / 9-frame windows',x['cold']),
                              ('Warm / previous prediction',x['warm'])],20)
    with np.load(OUT/'city_views.npz') as a:
        labels={'source':'Front camera',**{k:f'+{h:.1f} m / {p:.0f} deg' for k,(h,p) in VIEWS.items()}}
        cells=[]
        for k in ('source','low','high','flat','mid','steep'):
            title=np.empty((9,34,416,3),'uint8')
            title[:]=(13,32,43)
            for frame in title:cv2.putText(frame,labels[k],(11,23),cv2.FONT_HERSHEY_SIMPLEX,.56,(218,252,234),1,cv2.LINE_AA)
            cells.append(np.concatenate([title,a[k]],1))
        grid=np.concatenate([np.concatenate(cells[:3],2),np.concatenate(cells[3:],2)],1)
        encode_mp4(MEDIA/'city_views.mp4',grid,5)
        assert cv2.imwrite(str(MEDIA/'city_views.png'),grid[4,:,:,::-1])
    return info


def html():
    data=load('metrics')
    template=Path(__file__).with_name('v13.html').read_text()
    (OUT/'index.html').write_text(template.replace('__DATA__',json.dumps(data,allow_nan=False)))


def scores():
    assert load('eval/config')==check_links()
    tests=[r for r in load('pairs') if r['split']=='test']
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(record,tests))
    groups={k:[r for r in rows if r['dataset']==k] for k in ('multi','legacy','road')}
    summary={k:aggregate(v) for k,v in groups.items()}
    extra={k:aggregate([r for r in groups[k] if 'shift' in r['scores']],MAIN+EXTRA) for k in ('multi','road')}
    timings={k:float(np.median([r['timing'][k][0] for r in rows])) for k in ('v13','student','raw')}
    views={k:aggregate([r for r in groups['multi'] if r['view']==k]) for k in VIEWS}
    tr,st=load('train'),load('distill')
    for d in (tr,st):d.pop('steps')
    stats=dict(rows=rows,summary=summary,extra=extra,views=views,pose=response(groups['multi']),
               timings=timings,train=tr,distill=st)
    save('scores',stats)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['id','dataset','view','variant',*summary['multi']['scores']['v12']])
        writer.writeheader()
        for r in rows:
            for k,m in r['scores'].items():writer.writerow(dict(id=r['id'],dataset=r['dataset'],view=r['view'],variant=k,**m))
    for g,s in summary.items():
        for k,m in s['scores'].items():
            print(g,k,{a:round(m[a],4) for a in ('mae','ssim','delta_mae','edge_f1','occluded','visible_dt') if a in m})
    return stats


def report():
    stats=scores()
    save('metrics',dict(**stats,fresh=fresh()))
    html()


if __name__=='__main__':report()

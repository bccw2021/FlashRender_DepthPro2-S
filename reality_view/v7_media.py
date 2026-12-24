"""Offline JPEG contact sheets and H.264 video, always scored before compression."""
import cv2
import torch
from concurrent.futures import ThreadPoolExecutor
from mid_report import encode_mp4
from v7_common import *
from v7_evaluate import cases, loadx, loady, summarize

OUT=ROOT/'media'
cv2.setNumThreads(1)


def sheet(key,arr,cols):
    h=(len(arr)+cols-1)//cols
    a=np.zeros((h*H,cols*W,3),'uint8')
    for i,img in enumerate(arr):
        r,c=divmod(i,cols)
        a[r*H:r*H+H,c*W:c*W+W]=img
    assert cv2.imwrite(str(OUT/(key+'.jpg')),cv2.cvtColor(a,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])


def video(key,fps,frames,high):
    encode_mp4(OUT/(key+'.joint.mp4'),frames['joint'],fps)
    labels=[('camL','01  /  Adjacent +'),('camC','02  /  Primary'),('camR','03  /  Adjacent -')]
    if high:
        labels += [('ref','04  /  Side RGB-D warp'),('base','05  /  V6   +1.5 m'),('joint','06  /  V7   +1.5 m')]
    else:
        labels += [('base','04  /  Baseline'),('joint','05  /  V7 fusion'),('ref','06  /  Held-out RGB')]
    out=np.empty((len(frames['base']),2*(H+26),3*W,3),'uint8')
    for j,(k,title) in enumerate(labels):
        y,x=divmod(j,3)
        tile=out[:,y*(H+26):(y+1)*(H+26),x*W:(x+1)*W]
        tile[:,:26]=[15,43,51]
        tile[:,26:]=frames[k]
        for i,a in enumerate(tile):
            cap=title+(f'   /   {key}   #{i}' if j==0 else '')
            cv2.putText(a,cap,(9,18),cv2.FONT_HERSHEY_SIMPLEX,.46,(115,242,199) if k=='joint' else (228,240,242),1,cv2.LINE_AA)
    encode_mp4(OUT/(key+'.compare.mp4'),out,fps)


def export(key,rows=None):
    high=rows is None
    real=high or rows[0]['domain']=='real'
    scene=key[5:] if high else rows[0]['scene']
    c=0 if high else rows[0].get('cam',0)
    if real:
        rig=Rig(meta[scene])
        ids=list(range(len(rig.ts[0]))) if high else [r['i'] for r in rows]
        sensors=[[(0,i)]+rig.sources(0,i) for i in ids] if high else [r['sources'] for r in rows]
        t=rig.ts[c][ids]
        def rgb(a,j):return rig.get(a,j)[0] if j is not None else np.zeros((H,W,3),'uint8')
        center,left,right=[np.stack([rgb(*s[j]) for s in sensors]) for j in range(3)]
        age=[[round(int(ti-rig.ts[a][j])/1e6,2) if j is not None else None for a,j in s] for ti,s in zip(t,sensors)]
        cams=[rig.cams[a]['channel'] for a,_ in sensors[0]]
        times=((t-t[0])/1e9).round(4).tolist()
    else:
        left,right=np.load(OUT/(key+'_sources.npy'))
        center=torch.load(V6/'data'/(key+'.pt'),mmap=True,weights_only=True)['src'].numpy()
        ids=[r['i'] for r in rows]
        times=[i/20 for i in ids]
        cams=['0 m','−0.72 m','+0.72 m']
        age=[[0,0,0]]*len(ids)
    fps=round((len(ids)-1)/times[-1],5)
    frames=dict(camC=center,camL=left,camR=right)
    with np.load(ROOT/'eval'/(key+'.npz')) as a:
        for k in ('base','joint','weights') if high else a.files:frames[k]=a[k]
        if high:
            frames['ref']=a['warped']
            active=a['mask']
            holes=a['holes']
        else:
            frames['ref']=loady(rows)
            x=loadx(rows)
            holes=x[...,4]==0
            active=(x[...,11]>0)|(x[...,18]>0)
            if not real:active&=holes
    video(key,fps,frames,high)
    take=np.unique(np.linspace(0,len(ids)-1,min(49,len(ids))).round().astype(int))
    cols=int(np.ceil(np.sqrt(len(take))))
    small={k:v[take] for k,v in frames.items()}
    small['weights'][~active[take]]=0
    shade=(small['base']*.32).astype('uint8')
    shade[holes[take]]=[235,133,54]
    shade[active[take]]=[24,215,171]
    small['mask']=shade
    delta=np.abs(small['joint'].astype('int16')-small['base']).mean(-1)
    small['diff']=np.stack([delta*5,delta*3.2,delta*1.6],-1).clip(0,255).astype('uint8')
    if not high:
        err=lambda k:np.abs(small[k].astype('int16')-small['ref']).mean(-1)
        gain=err('base')-err('joint')
        small['gain']=np.stack([-gain*6,gain*6,gain*4],-1).clip(0,255).astype('uint8')
    for k,v in small.items():sheet(key+'.'+k,v,cols)
    print(key,len(ids),fps)
    return dict(key=key,domain='high' if high else 'real' if real else 'sim',n=len(ids),cols=cols,
                ids=[ids[i] for i in take],indices=take.tolist(),times=[times[i] for i in take],
                age=[age[i] for i in take],cams=cams,fps=fps,fields=list(small),
                scores=None if high else summarize([metrics[key]]))


if __name__=='__main__':
    meta={a['name']:a for a in load('rigs')}
    metrics=load('metrics')['rows']
    jobs=[('high_'+r['name'],None) for r in load('high')]+list(cases().items())
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(lambda a:export(*a),jobs))
    save('media',results)
    print('complete',len(results))

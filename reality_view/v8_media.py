"""Offline synchronized previews for all test sequences and calibrated depth samples."""
from concurrent.futures import ThreadPoolExecutor
import cv2
from mid_report import encode_mp4
from v8_common import *
from v8_evaluate import summarize
from safetensors.numpy import load_file

OUT=ROOT/'media'
cv2.setNumThreads(1)


def sheet(key,arr,cols):
    h=(len(arr)+cols-1)//cols
    a=np.zeros((h*H,cols*W,3),'uint8')
    for i,img in enumerate(arr):
        r,c=divmod(i,cols)
        a[r*H:r*H+H,c*W:c*W+W]=img
    assert cv2.imwrite(str(OUT/(key+'.jpg')),cv2.cvtColor(a,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])


def movie(key,frames,fps,real):
    encode_mp4(OUT/(key+'.v8.mp4'),frames['v8'],fps)
    panels=[('front','Front'),('map','V7 cyan  /  New amber'),('mem','3D memory'),
            ('v7','V7  /  +1.5 m'),('v8','V8  /  +1.5 m'),('diff','RGB change x 5') if real else ('gt','Target')]
    out=np.empty((len(frames['v8']),2*(H+26),3*W,3),'uint8')
    for j,(k,title) in enumerate(panels):
        y,x=divmod(j,3)
        tile=out[:,y*(H+26):(y+1)*(H+26),x*W:(x+1)*W]
        tile[:,:26]=[15,43,51]
        tile[:,26:]=frames[k]
        for i,a in enumerate(tile):
            cap=title+(f'   /   {key}   #{i}' if j==0 else '')
            cv2.putText(a,cap,(9,18),cv2.FONT_HERSHEY_SIMPLEX,.46,(115,242,199) if k=='v8' else (228,240,242),1,cv2.LINE_AA)
    encode_mp4(OUT/(key+'.compare.mp4'),out,fps)


def export(key):
    real=key.startswith('high_')
    with np.load(ROOT/'eval'/(key+'.npz')) as a:
        if real:
            frames={k:a[k] for k in ('v8','learned')}
            frames['mem']=a['memory']
            m=a['count']>0
        else:frames=dict(a)
    if real:
        rig=pool[key[5:]]
        frames['front']=np.load(V7/'frames'/(rig.name+'_0_rgb.npy'),mmap_mode='r')
        with np.load(V7/'eval'/(key+'.npz')) as a:
            frames['v7'],frames['v6'],h,s=a['joint'],a['base'],a['holes'],a['mask']
        t=(rig.ts[0]-rig.ts[0][0])/1e9
        group='real'
        score=None
    else:
        with np.load(ROOT/'data'/(key+'.src.npz')) as a:frames['front']=a['rgb'][:,0].copy()
        with np.load(ROOT/'data'/(key+'.truth.npz')) as a:frames['gt']=a['target']
        x=np.load(ROOT/'data'/(key+'.x.npy'))
        h,s,m=[x[...,j]>0 for j in (6,7,11)]
        frames['mem']=x[...,8:11]
        t=np.arange(len(x))/20
        group=metrics[key]['split']
        score=summarize([metrics[key]])['methods']
    n=len(h)
    fps=round((n-1)/t[-1],5)
    shade=(frames['v7']*.38).astype('uint8')
    shade[h]=[97,65,91]
    shade[s]=[27,201,194]
    shade[m&~s]=[255,179,49]
    frames['map']=shade
    frames['diff']=(np.abs(frames['v7'].astype('int16')-frames['v8'])*5).clip(0,255).astype('uint8')
    movie(key,frames,fps,real)
    take=np.unique(np.linspace(0,n-1,min(49,n)).round().astype(int))
    cols=int(np.ceil(np.sqrt(len(take))))
    for name,v in frames.items():sheet(key+'.'+name,v[take],cols)
    print(key,n)
    return dict(key=key,n=n,cols=cols,ids=take.tolist(),times=t[take].round(4).tolist(),group=group,
                fields=list(frames),score=score,c7=float(s.sum()/h.sum()),c8=float((s|m).sum()/h.sum()),
                curves=[[float(s[i].sum()/h[i].sum()),float((s[i]|m[i]).sum()/h[i].sum())] for i in take])


def lidar():
    rig=pool['av2']
    labels=load('lidar')
    state=load_file(WEIGHTS/'align.safetensors')
    records=[]
    for n in (129,138,148,156):
        for c in (0,1,6):
            r=next(v for v in labels if v['n']==n and v['c']==c)
            rgb,depth,k,_=rig.get(c,r['i'])
            with np.load(ROOT/'lidar'/('%03d.npz'%n)) as a:ix,gt=a[f'ix{c}'],a[f'z{c}']
            u,v=ix%W,ix//W
            z=depth.ravel()[ix]
            fx,fy,cx,cy=k
            y=(v+.5-cy)/fy
            f=np.column_stack([.7*(np.log(z)-2.5),4/z,2*abs((u+.5-cx)/fx),3*y,np.clip(y*z/2,-2,2),
                               np.full(len(ix),(fx-350)/150),np.minimum(2,z/50)]).astype('float32')
            for j in [0,2,4]:
                f=f@state[f'regressor.{j}.weight'].T+state[f'regressor.{j}.bias']
                if j!=4:f=f/(1+np.exp(-f))
            corrected=z*np.exp(.39*np.tanh(f[:,0]))
            overlay=(rgb*.52).astype('uint8')
            points=cv2.applyColorMap(np.uint8(np.minimum(gt,55)*4.6),cv2.COLORMAP_TURBO)[:,0,::-1]
            overlay[v,u]=points
            panels=[rgb,overlay]
            for pred in (z,corrected):
                a=(rgb*.42).astype('uint8')
                e=np.abs(pred/gt-1)
                a[v,u]=np.where((e<.1)[:,None],[32,235,160],np.where((e<.25)[:,None],[247,196,67],[255,65,68]))
                panels.append(a)
            name=f'lidar_{n}_{c}'
            sheet(name,panels,2)
            records.append(dict(key=name,n=n,c=rig.cams[c]['channel'],count=len(ix),i=r['i'],
                                before=float(abs(z/gt-1).mean()),after=float(abs(corrected/gt-1).mean())))
    save('panels',records)


if __name__=='__main__':
    pool=rigs()
    metrics=load('metrics')['rows']
    lidar()
    keys=['high_'+r['name'] for r in load('high')]+list(metrics)
    with ThreadPoolExecutor(max_workers=3) as workers:
        items=list(workers.map(export,keys))
    save('media',items)
    print('complete',len(keys))

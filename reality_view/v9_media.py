"""Offline synchronized previews for all test sequences and calibrated depth samples."""
from concurrent.futures import ThreadPoolExecutor
import cv2
from mid_report import encode_mp4
from v9_common import *
from v9_evaluate import summarize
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
    encode_mp4(OUT/(key+'.v9.mp4'),frames['full'],fps)
    panels=[('track','Front tracks'),('map','Vehicle amber  /  Static teal'),('mem','Aligned history'),
            ('v8','V8  /  +1.5 m'),('full','V9  /  +1.5 m'),('diff','RGB change x 5') if real else ('gt','Target')]
    out=np.empty((len(frames['full']),2*(H+26),3*W,3),'uint8')
    for j,(k,title) in enumerate(panels):
        y,x=divmod(j,3)
        tile=out[:,y*(H+26):(y+1)*(H+26),x*W:(x+1)*W]
        tile[:,:26]=[15,43,51]
        tile[:,26:]=frames[k]
        for i,a in enumerate(tile):
            cap=title+(f'   /   {key}   #{i}' if j==0 else '')
            cv2.putText(a,cap,(9,18),cv2.FONT_HERSHEY_SIMPLEX,.46,(115,242,199) if k=='full' else (228,240,242),1,cv2.LINE_AA)
    encode_mp4(OUT/(key+'.compare.mp4'),out,fps)

PALETTE=np.array([[255,195,68],[58,237,210],[139,166,252],[252,133,175],[191,230,80],[255,152,91]],'uint8')


def overlay(rgb,ids):
    result=rgb.copy()
    for frame,label in zip(result,ids):
        mask=cv2.resize(label,(W,H),interpolation=cv2.INTER_NEAREST)
        for j in np.unique(mask):
            if not j:continue
            m=(mask==j).astype('uint8')
            color=PALETTE[(j-1)%len(PALETTE)]
            line=tuple(int(a) for a in color)
            x,y,w,h=cv2.boundingRect(m)
            keep=m>0
            frame[keep]=frame[keep]*.68+color*.32
            contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame,contours,-1,line,1)
            x=min(x,W-37)
            y=max(13,y)
            cv2.rectangle(frame,(x,y-13),(x+36,y),line,-1)
            cv2.putText(frame,f'#{j}',(x+2,y-3),cv2.FONT_HERSHEY_SIMPLEX,.34,(13,32,31),1,cv2.LINE_AA)
    return result


def export(key):
    real=key.startswith('high_')
    with np.load(ROOT/'eval'/(key+'.npz')) as a:frames=dict(a)
    with np.load(ROOT/'data'/(key+'.npz')) as a:mem,ids=a['full'],a['ids']
    with np.load(V8/'eval'/(key+'.npz')) as a:frames['v8']=a['v8']
    if real:
        rig=pool[key[5:]]
        src=np.load(V7/'frames'/(rig.name+'_0_rgb.npy'),mmap_mode='r')
        t=(rig.ts[0]-rig.ts[0][0])/1e9
        with np.load(V7/'eval'/(key+'.npz')) as a:
            hole=a['holes']
            frames['v7']=a['joint']
    else:
        with np.load(V8/'data'/(key+'.src.npz')) as a:
            src=a['rgb'][:,0].copy()
            hole=a['hole']
            frames['v7']=a['v7']
        with np.load(V8/'data'/(key+'.truth.npz')) as a:
            frames['gt']=a['target']
            body=a['body']
        t=np.arange(len(src))/20
    frames['track']=overlay(src,ids)
    frames['mem']=mem[...,:3]
    shade=(frames['v8']*.42).astype('uint8')
    shade[mem[...,3]>0]=[17,174,171]
    shade[mem[...,6]>0]=[255,187,47]
    frames['map']=shade
    frames['diff']=(np.abs(frames['full'].astype('int16')-frames['v8'])*5).clip(0,255).astype('uint8')
    if not real:
        left=np.zeros_like(body)
        for j in (1,2,3):left[j:]|=body[:-j]&~body[j:]
        mark=(frames['gt']*.56).astype('uint8')
        mark[hole&left]=[228,110,160]
        mark[hole&body]=[117,171,255]
        frames['gtmask']=mark
    n=len(hole)
    fps=round((n-1)/t[-1],6)
    movie(key,frames,fps,real)
    take=np.unique(np.linspace(0,n-1,min(49,n)).round().astype(int))
    cols=int(np.ceil(np.sqrt(len(take))))
    for name,v in frames.items():sheet(key+'.'+name,v[take],cols)
    counts=load('data/'+key)
    r=records[key]
    print(key,n)
    return dict(key=key,n=n,cols=cols,ids=take.tolist(),times=t[take].round(4).tolist(),group=r['split'],
                fields=list(frames),scores=None if real else summarize([r])['methods'],
                tracks=[len(counts[i]) for i in take],dyn=[int((mem[i,...,6]>0).sum()) for i in take],
                c8=r['v8cover']/r['holes'],c9=r['v9cover']/r['holes'])


def panels():
    rig=pool['av2']
    rows=[]
    for r in load('labels')['rows']:
        if r['c'] not in (0,1,6) or r['split']!='test' or r['n']%5:continue
        key=r['key']
        rgb=rig.get(r['c'],r['i'])[0]
        with np.load(ROOT/'labels'/(key+'.npz')) as a:gt=a['ids']
        with np.load(ROOT/'eval'/(key+'.npz')) as a:pred=a['mask']
        comp=overlay(np.stack([rgb,rgb]),[gt,pred.astype('int32')])
        sheet(key,comp,2)
        rows.append(dict(key=key,c=rig.cams[r['c']]['channel'],i=r['i'],n=r['n'],count=r['boxes'],
                         found=int(pred.max())))
    save('panels',rows)


if __name__=='__main__':
    pool=rigs()
    records=load('metrics')['rows']
    panels()
    with ThreadPoolExecutor(max_workers=3) as workers:
        items=list(workers.map(export,records))
    save('media',items)
    print('complete',len(items))

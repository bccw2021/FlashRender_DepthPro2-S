"""Native-resolution video and WebP contact sheets for an offline scrubber."""
import json
from pathlib import Path
import cv2
import numpy as np
from mid_report import encode_mp4
from v2_report import save_sprite
from v3_evaluate import ROOT,cases,read,METHODS

MEDIA=ROOT/'media'
cv2.setNumThreads(1)


def compare(name,src,ref,v2,pred,sim):
    width=src.shape[2]
    scale=width/416.
    height=round(scale*26)
    def label(im,txt,accent=False):
        bg=np.full((height,width,3),[17,45,55] if not accent else [13,94,91],dtype='uint8')
        cv2.putText(bg,txt,(round(9*scale),round(18*scale)),cv2.FONT_HERSHEY_SIMPLEX,
                    .48*scale,(238,250,248),max(1,int(scale)),cv2.LINE_AA)
        return np.vstack([bg,im])
    result=[]
    for i,(a,b,c,d) in enumerate(zip(src,ref,v2,pred)):
        result.append(np.vstack([np.hstack([label(a,f'{name}  /  input   {i:02}'),
                                         label(b,'Simulated high camera' if sim else 'Projection   /   gray = unknown')]),
                                 np.hstack([label(c,'V2   /   FlashRender + fill'),label(d,'V3   /   student   +1.5 m',True)])]))
    return np.stack(result)


def media(r):
    name=r['id']
    d=read(r)
    with np.load(ROOT/'eval'/(name+'.npz')) as data:
        a={k:data[k] for k in data.files}
    sim='target' in d
    src=d['src'].numpy()
    warp=a['warp']
    warp[~a['valid']]=[92,99,106]
    ref=d['target'].numpy() if sim else warp
    diag=ref.copy()
    if 'actor' in d:
        diag[d['actor'].numpy()]=[58,195,172]
        diag[d['ghost'].numpy()&~a['valid']]=[252,158,54]
    else:
        diag[a['reject']]=[252,158,54]
        diag[a['history']]=[58,195,172]
    arrays=dict(src=src,ref=ref,diag=diag)
    arrays.update({k:a[k] for k in METHODS if k in a})
    if sim:arrays['warp']=warp
    for k,values in arrays.items():
        layout=save_sprite(MEDIA/f'{name}.{k}.webp',values)
    clip=compare(name,src,ref,a['v2'],a['distill'],sim)
    encode_mp4(MEDIA/f'{name}.compare.mp4',clip,20)
    encode_mp4(MEDIA/f'{name}.v3.mp4',a['distill'],20)
    print(name,list(src.shape))
    assert cv2.imwrite(str(MEDIA/f'{name}.jpg'),clip[len(clip)//2,:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])
    return dict(name=name,frames=len(src),layout=layout,channels=list(arrays),sim=sim,cross='actor' in d)


if __name__=='__main__':
    index={r['id']:media(r) for r in cases()}
    (ROOT/'media.json').write_text(json.dumps(index,indent=2))
    print('complete')


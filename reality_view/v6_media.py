"""Native-resolution video and WebP contact sheets for an offline scrubber."""
import json
from pathlib import Path
import cv2
import numpy as np
from mid_report import encode_mp4
from v2_report import save_sprite
from v6_evaluate import ROOT,cases,data as read,METHODS

MEDIA=ROOT/'media'
cv2.setNumThreads(1)


def compare(name,src,ref,v3,pred,sim):
    width=src.shape[2]
    scale=width/416.
    height=round(scale*26)
    def label(im,txt,accent=False):
        bg=np.full((height,width,3),[17,45,55] if not accent else [13,94,91],dtype='uint8')
        cv2.putText(bg,txt,(round(9*scale),round(18*scale)),cv2.FONT_HERSHEY_SIMPLEX,
                    .48*scale,(238,250,248),max(1,int(scale)),cv2.LINE_AA)
        return np.vstack([bg,im])
    result=[]
    for i,(a,b,c,d) in enumerate(zip(src,ref,v3,pred)):
        result.append(np.vstack([np.hstack([label(a,f'{name}  /  input   {i:02}'),
                                         label(b,'Simulated high camera' if sim else 'Projection   /   gray = unknown')]),
                                 np.hstack([label(c,'V5   /   temporal'),label(d,'V6   /   layered   +1.5 m',True)])]))
    return np.stack(result)


def media(r):
    name=r['id']
    d=read(r)
    with np.load(ROOT/'eval'/(name+'.npz')) as data:
        a={k:data[k] for k in data.files}
    sim='target' in d
    src=d['src'].numpy()
    warp=a['v5'].copy()
    warp[~a['valid']]=[92,99,106]
    ref=d['target'].numpy() if sim else warp
    diag=src.copy()
    for i,img in enumerate(src):
        ids=cv2.resize(a['ids'][i].astype('float32'),(img.shape[1],img.shape[0]),interpolation=cv2.INTER_NEAREST)
        for row in a['tracks'][i]:
            if not row[0]:continue
            tid=int(row[0])
            mask=ids==tid
            color=np.array([[66,219,193],[252,179,74],[124,168,255],[237,99,149],[187,130,254]][(tid-1)%5])
            diag[i][mask]=(img[mask]*.42+color*.58).astype('uint8')
            ys,xs=np.where(mask)
            if len(xs)<200:continue
            x,y=int(xs.mean()),int(ys.mean())
            tag='#'+str(tid)
            cv2.putText(diag[i],tag,(x-8,y),0,.44,(15,32,43),3,cv2.LINE_AA)
            cv2.putText(diag[i],tag,(x-8,y),0,.44,(255,255,255),1,cv2.LINE_AA)
    memory=warp.copy()
    memory[(a['age']>0)&(a['age']<=24)]=[58,195,172]
    memory[a['age']>24]=[252,158,54]
    layered=a['v6'].copy()
    m=(a['fg']>=128)&~a['valid']
    layered[m]=(.4*layered[m]+.6*np.array([255,162,49])).astype('uint8')
    cloud=src.copy()
    for i,p in enumerate(a['cloud']):
        c=cv2.resize(p,(src.shape[2],src.shape[1]),interpolation=cv2.INTER_NEAREST)>0
        cloud[i]=warp[i]
        cloud[i][c]=[232,99,181]
    inv=(a['inv'].astype('float32')/4096*210).clip(0,255).astype('uint8')
    depth=np.stack([cv2.applyColorMap(q,cv2.COLORMAP_TURBO)[:,:,::-1] for q in inv])
    arrays=dict(src=src,ref=ref,diag=diag,memory=memory,layer=layered,cloud=cloud,depth=depth)
    if 'actor' in d:
        truth=ref.copy()
        truth[d['actor'].numpy()]=[58,195,172]
        truth[d['ghost'].numpy()&~a['valid']]=[252,158,54]
        arrays['risk']=truth
    arrays.update({k:a[k] for k in METHODS if k in a})
    if sim:arrays['warp']=warp
    for k,values in arrays.items():
        layout=save_sprite(MEDIA/f'{name}.{k}.webp',values)
    clip=compare(name,src,ref,a['v5'],a['v6'],sim)
    encode_mp4(MEDIA/f'{name}.compare.mp4',clip,20)
    encode_mp4(MEDIA/f'{name}.v6.mp4',a['v6'],20)
    if r['frames']>9:
        encode_mp4(MEDIA/f'{name}.tracks.mp4',diag,20)
    with (MEDIA/f'{name}.tracks.json').open('w') as f:
        json.dump(dict(columns=['id','X','Y','Z','Vx','Vy','Vz','observations','area','lateral','width','height','length','yaw','confidence','stored_points'],frames=[
            frame[frame[:,0]>0].tolist() for frame in a['tracks']]),f)
    print(name,list(src.shape))
    assert cv2.imwrite(str(MEDIA/f'{name}.jpg'),clip[len(clip)//2,:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])
    return dict(name=name,frames=len(src),layout=layout,channels=list(arrays),sim=sim,cross='actor' in d)


if __name__=='__main__':
    index={r['id']:media(r) for r in cases()}
    (ROOT/'media.json').write_text(json.dumps(index,indent=2))
    print('complete')



"""Create independent camera histories and project cuboids for unseen AV2 logs."""
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import time
import cv2
import pyarrow.feather as ft
import torch
from v10_common import *
from v10_fetch import CAM
from v9_labels import CLASSES,CORNERS
from v7_index import av_pose
from v3_demo import depth_model,KVCache,autocast_for,to_normalized_tensor

cv2.setNumThreads(1)


def metadata(j,r,root=ROOT):
    path=root/'raw'/r['log']
    def read(k):return ft.read_table(path/(k+'.feather')).to_pylist()
    intr,ext=[{x['sensor_name']:x for x in read('calibration/'+k)} for k in ('intrinsics','egovehicle_SE3_sensor')]
    poses={x['timestamp_ns']:av_pose(x) for x in read('city_SE3_egovehicle')}
    origin=poses[min(poses)][:3,3].copy()
    for p in poses.values():p[:3,3]-=origin
    all_ts=np.array(sorted(poses))
    cams=[]
    for cam in CAM:
        files=[k for k,_ in r['files'] if k.startswith('sensors/cameras/'+cam+'/')]
        ts=np.array([int(Path(p).stem) for p in files])
        assert len(ts)==84 and np.all(np.diff(ts)>0)
        times=all_ts[abs(ts[:,None]-all_ts).argmin(1)]
        assert np.max(abs(ts-times))<100000
        q=intr[cam]
        w,h=q['width_px'],q['height_px']
        ch=round(w*H/W)
        y=(h-ch)//2
        k=[q['fx_px']*W/w,q['fy_px']*H/ch,(q['cx_px']+.5)*W/w,(q['cy_px']+.5-y)*H/ch]
        cams.append(dict(channel=cam,K=k,pose=(np.stack([poses[t] for t in times])@av_pose(ext[cam])).tolist(),
                         ts=ts.tolist(),files=files,crop=[y,y+ch]))
    meta=dict(name='log%02d'%j,log=r['log'],split=r['split'],cams=cams)
    groups=defaultdict(list)
    ann=read('annotations')
    stamps=sorted({a['timestamp_ns'] for a in ann})
    for a in ann:
        if a['category'] not in CLASSES:continue
        t=a['timestamp_ns']
        dims=np.array([a[k+'_m'] for k in ('length','width','height')])
        groups[a['track_uuid']].append((t,poses[t]@av_pose(a),dims,a['num_interior_pts']))
    tracks=defaultdict(list)
    for idx,seq in enumerate(groups.values(),1):
        seq.sort(key=lambda q:q[0])
        for i,(t,p,d,n) in enumerate(seq):
            prev=[q for q in seq[max(i-4,0):i] if 0<t-q[0]<=480000000]
            v=(p[:3,3]-prev[0][1][:3,3])*(1e9/(t-prev[0][0])) if prev else np.zeros(3)
            tracks[t].append((idx,p,d,v,bool(prev),n))
    return meta,tracks,stamps,len(groups)


def label(r,rig,tracks,total,root=ROOT):
    key=r['key']
    c,i=r['c'],r['i']
    pose=rig.poses[c][i]
    k=np.array(rig.k[c])/2
    fx,fy,cx,cy=k
    world_to_cam=np.linalg.inv(pose)
    inst=np.zeros((128,208),'int32')
    depth=np.full_like(inst,1e6,dtype='float32')
    rows=[]
    for idx,m,d,v,valid,pts in tracks[r['stamp']]:
        if pts<3:continue
        mat=world_to_cam@m
        vel=world_to_cam[:3,:3]@v
        mat[:3,3]+=vel*((r['image']-r['stamp'])*1e-9)
        x,y,z=mat[:3,3]
        if not 2.5<z<50 or abs(x)>z*1.2+5:continue
        corners=(CORNERS*d)@mat[:3,:3].T+mat[:3,3]
        uv=corners[:,:2]/corners[:,2:].clip(.2)*[fx,fy]+[cx,cy]
        l,t=np.maximum(0,np.floor(uv.min(0)).astype(int))
        btm=np.minimum([208,128],np.ceil(uv.max(0)).astype(int))
        right,bot=btm
        if l>=right or t>=bot:continue
        yy,xx=np.mgrid[t:bot,l:right]
        rays=np.stack([(xx+.5-cx)/fx,(yy+.5-cy)/fy,np.ones_like(xx)],-1)@mat[:3,:3]
        center=mat[:3,3]@mat[:3,:3]
        with np.errstate(divide='ignore'):
            a=(center-.5*d)/rays
            b=(center+.5*d)/rays
        near=np.minimum(a,b).max(-1)
        far=np.maximum(a,b).min(-1)
        sub=depth[t:bot,l:right]
        ok=(near>0)&(near<=far)&(near<sub)
        sub[ok]=near[ok]
        inst[t:bot,l:right][ok]=idx
        direction=mat[[0,2],0]
        direction/=max(1e-6,np.linalg.norm(direction))
        rows.append([idx,x,y,z,*d,*vel[[0,2]],*direction,int(valid)])
    # Z-buffer occlusion is resolved among annotated vehicles.
    counts=np.bincount(inst.ravel(),minlength=total+1)
    rows=[a for a in rows if counts[int(a[0])]>=12]
    inst[~np.isin(inst,[a[0] for a in rows])]=0
    arr=np.array(rows,dtype='float32').reshape(-1,12)
    write(root/'labels'/(key+'.npz'),ids=inst,boxes=arr)
    r.update(boxes=len(rows),pixels=int((inst>0).sum()),moving=sum(1 for a in rows if a[-1] and np.hypot(*a[7:9])>1))
    return r


def frame(meta,c,i,root=ROOT):
    cam=meta['cams'][c]
    path=root/'raw'/meta['log']/cam['files'][i]
    img=cv2.imread(str(path))
    assert img is not None,path
    return cv2.resize(img[slice(*cam['crop'])],(W,H),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()


@torch.inference_mode()
def cache(meta,model,root=ROOT):
    for c,cam in enumerate(meta['cams']):
        files=[root/'frames'/(meta['name']+'_'+str(c)+s) for s in ('_rgb.npy','_z.npy')]
        if all(x.exists() for x in files):continue
        ctx=KVCache(16)
        rgb,z=[],[]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for a in pool.map(lambda i:frame(meta,c,i,root),range(len(cam['ts']))):
                x=to_normalized_tensor(a,torch.device('cuda'))[None]
                with autocast_for(x.device,model.precision)():
                    taps,grid=model.encoder.encode(x,ctx)
                d=cam['K'][0]/(W*model.decode_frame(taps,grid)[0,0])
                rgb.append(a)
                z.append(d.clamp(.5,180.).half())
        z=torch.stack(z).cpu().numpy()
        assert np.isfinite(z).all()
        for p,data in zip(files,(np.stack(rgb),z)):
            with p.with_suffix('.part').open('wb') as f:np.save(f,data)
            p.with_suffix('.part').replace(p)


if __name__=='__main__':
    records=[dict(r,rig='av2',group='legacy_'+r['split']) for r in load9('labels')['rows']]
    metas=[]
    model=depth_model()
    for j,r in enumerate(load('download')):
        path=ROOT/'raw'/r['log']
        start=time.monotonic()
        while not all((path/k).exists() for k,_ in r['files']):
            if time.monotonic()-start>480:raise TimeoutError(r['log'])
            time.sleep(3)
        meta,tracks,stamps,total=metadata(j,r)
        metas.append(meta)
        rig=Extra(meta)
        cache(meta,model)
        batch=[]
        for n,t in enumerate(stamps):
            # Choose nearest exposure and require a previous image in the same camera.
            ix=[int(abs(ts-t).argmin()) for ts in rig.ts]
            if min(ix)<1 or max(abs(int(ts[i])-t) for ts,i in zip(rig.ts,ix))>28_000_000:continue
            for c,i in enumerate(ix):
                batch.append(dict(key='%s_%03d_%d'%(rig.name,n,c),rig=rig.name,c=c,i=i,n=n,
                                  stamp=t,image=int(rig.ts[c][i]),split=r['split'],group=r['split']))
        assert len(batch)>75 and len({(a['c'],a['i']) for a in batch})==len(batch)
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows=list(pool.map(lambda a:label(a,rig,tracks,total),batch))
        records.extend(rows)
        print(rig.name,r['split'],len(rows),sum(a['boxes'] for a in rows),sum(a['moving'] for a in rows))
    summary={}
    for key in sorted({r['group'] for r in records}):
        items=[r for r in records if r['group']==key]
        summary[key]=dict(images=len(items),boxes=sum(a['boxes'] for a in items),moving=sum(a['moving'] for a in items))
    save('rigs',metas)
    save('labels',dict(rows=records,summary=summary))
    print('complete',summary)

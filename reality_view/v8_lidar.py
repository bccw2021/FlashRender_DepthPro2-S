"""Sparse target-only depth from AV2 sweeps. XYZ is already in sweep-time ego."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import pyarrow.feather as ft
from v8_common import *
from v7_index import av_pose
from camera import offset


def sparse(p,k,dt):
    fx,fy,cx,cy=k
    x,y,z=p.T
    u=x*fx/z+cx
    v=y*fy/z+cy
    keep=(z>=1.5)&(z<=80)&(u>=0)&(u<W)&(v>=0)&(v<H)&(abs(dt)<=35_000_000)
    idx=np.int32(v[keep])*W+np.int32(u[keep])
    occ=np.full(W*H,np.inf,'float32')
    np.minimum.at(occ,idx,z[keep])
    pixels=np.flatnonzero(np.isfinite(occ))
    return pixels.astype('int32'),occ[pixels],int(np.abs(dt[keep]).sum()),int(keep.sum())


def project(item):
    n,path=item
    stamp=int(path.stem)
    ego=poses[stamp].copy()
    ego[:3,3]-=origin
    sweep=ft.read_table(path,use_threads=False)
    xyz=np.column_stack([sweep[a].to_numpy() for a in 'xyz']).astype('float32')
    times=stamp+sweep['offset_ns'].to_numpy().astype('int64')
    world=xyz@ego[:3,:3].T+ego[:3,3]
    labels={}
    rows=[]
    for c,ts in enumerate(rig.ts):
        # Choose the image nearest the median return time in this camera's azimuth.
        pivot=int(abs(ts-stamp-50_000_000).argmin())
        rel=np.linalg.solve(rig.poses[c][pivot],ego)
        ray=xyz@rel[:3,:3].T+rel[:3,3]
        front=(ray[:,2]>1.5)&(abs(ray[:,0])<.22*ray[:,2])
        phase=int(np.median(times[front]-stamp))
        i=int(abs(ts-stamp-phase).argmin())
        pose=rig.poses[c][i]
        p=(world-pose[:3,3])@pose[:3,:3]
        dt=times-ts[i]
        ix,z,time_sum,valid=sparse(p,rig.k[c],dt)
        assert len(ix)>200,(n,c,len(ix))
        labels[f'ix{c}']=ix
        labels[f'z{c}']=z
        record=dict(n=n,split=split(n),stamp=stamp,i=i,c=c,image=int(ts[i]),pixels=len(ix),
                    mean_dt_ms=time_sum/valid/1e6)
        if c==0:
            high=pose@offset(1.5,10.)
            h=(world-high[:3,3])@high[:3,:3]
            labels['hi'],labels['hz'],_,_=sparse(h,rig.k[0],dt)
            record['high_pixels']=len(labels['hi'])
        rows.append(record)
    write(ROOT/'lidar'/f'{n:03d}.npz',**labels)
    return rows


if __name__=='__main__':
    rig=rigs()['av2']
    poses={r['timestamp_ns']:av_pose(r) for r in ft.read_table(AV/'city_SE3_egovehicle.feather').to_pylist()}
    origin=poses[min(poses)][:3,3].copy()
    paths=sorted((AV/'sensors/lidar').glob('*.feather'))
    assert len(paths)==157
    with ThreadPoolExecutor(max_workers=5) as pool:rows=sum(pool.map(project,enumerate(paths)),[])
    for k in ['train','val','test','buffer']:
        a=[r for r in rows if r['split']==k]
        print(k,len(a),sum(r['pixels'] for r in a),np.mean([r['mean_dt_ms'] for r in a]))
    print('unique pairs',len(set((r['c'],r['i']) for r in rows)))
    save('lidar',rows)
    print('complete')

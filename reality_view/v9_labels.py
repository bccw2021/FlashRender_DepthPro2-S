"""Build vehicle targets from AV2 cuboids in world coordinates. No labels at inference."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import pyarrow.feather as ft
from v7_index import av_pose
from v9_common import *

CLASSES=('REGULAR_VEHICLE','LARGE_VEHICLE','TRUCK')
CORNERS=np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])


def trajectories():
    ego={r['timestamp_ns']:av_pose(r) for r in ft.read_table(AV/'city_SE3_egovehicle.feather').to_pylist()}
    origin=ego[min(ego)][:3,3].copy()
    ids={}
    seq=defaultdict(list)
    stamps={r['stamp']:r['n'] for r in load8('lidar')}
    for a in ft.read_table(AV/'annotations.feather').to_pylist():
        if a['category'] not in CLASSES:continue
        t=a['timestamp_ns']
        n=stamps[t]
        idx=ids.setdefault(a['track_uuid'],len(ids)+1)
        if split(n)=='buffer':continue
        mat=ego[t]@av_pose(a)
        mat[:3,3]-=origin
        dims=np.array([a['length_m'],a['width_m'],a['height_m']])
        seq[split(n),idx].append((t,n,mat,dims,a['num_interior_pts']))
    scans=defaultdict(list)
    for (group,idx),series in seq.items():
        series.sort()
        for i,(t,n,mat,dims,points) in enumerate(series):
            # Several past annotations reduce finite difference noise. Cold starts have no speed loss.
            options=[o for o in series[max(0,i-4):i] if 0<t-o[0]<=480_000_000]
            v=np.zeros(3)
            if options:
                old=options[0]
                v=(mat[:3,3]-old[2][:3,3])*(1e9/(t-old[0]))
                assert split(n)==split(old[1]) and old[1]<n
            scans[n].append((idx,mat,dims,v,len(options)>0,points))
    return scans,len(ids)


def label(r):
    c=r['c']
    i=r['i']
    pose=rig.poses[c][i]
    k=np.array(rig.k[c])/2
    fx,fy,cx,cy=k
    world_to_cam=np.linalg.inv(pose)
    inst=np.zeros((128,208),'int32')
    depth=np.full_like(inst,1e6,dtype='float32')
    rows=[]
    for idx,m,d,v,valid,pts in scans[r['n']]:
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
    key=realkey(r)
    arr=np.array(rows,dtype='float32').reshape(-1,12)
    write(ROOT/'labels'/(key+'.npz'),ids=inst,boxes=arr)
    return dict(key=key,c=c,i=i,n=r['n'],split=r['split'],boxes=len(rows),pixels=int((inst>0).sum()),
                tracks=[a[0] for a in rows],moving=sum(1 for a in rows if a[-1] and np.hypot(*a[7:9])>1))


def simboxes(r,i):
    # Same MT19937 draws as crossing.cpp and v6_follow.cpp in sensor coordinates.
    random=np.random.RandomState(r['seed']).randint(0,2**32,size=3,dtype=np.uint32).astype(float)/2**32
    off=-.45+.9*random[0]
    rows=[]
    for idx,(vx,x,z,vz,cls) in enumerate(r['cars'],1):
        if cls==4:
            h=(.81+.39*random[1])*(2.10 if r['seed']%3==1 else 1.56)
            dims=[4.61*(.83+.35*random[2]),1.93,h]
            yaw=[np.sign(vx),0.]
        else:
            h=.31+1.27*(.82+.57*random[1])
            dims=[4.4,2.11,h]
            yaw=[0.,1.]
        rows.append([idx,x+vx*i/20-off,1.45-h/2,z+(vz-r['speed'])*i/20,*dims,vx,vz,*yaw,1.])
    return np.asarray(rows,'float32').reshape(-1,12)


if __name__=='__main__':
    rig=rigs()['av2']
    scans,total=trajectories()
    items=[r for r in load8('lidar') if r['split']!='buffer']
    with ThreadPoolExecutor(max_workers=5) as pool:records=list(pool.map(label,items))
    summary={}
    for group in ('train','val','test'):
        rows=[r for r in records if r['split']==group]
        summary[group]=dict(images=len(rows),boxes=sum(a['boxes'] for a in rows),
                 moving=sum(a['moving'] for a in rows),tracks=len(set(i for a in rows for i in a['tracks'])))
    save('labels',dict(total=total,summary=summary,rows=records))
    print('complete',summary)

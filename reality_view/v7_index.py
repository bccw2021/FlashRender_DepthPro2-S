"""Join image files to intrinsics, sensor extrinsics and ego poses by capture time."""
import cv2
from scipy.spatial.transform import Rotation
import pyarrow.feather as feather
from collections import defaultdict
from v7_common import *


def transform(q,t):
    a=np.eye(4)
    a[:3,:3]=Rotation.from_quat(np.roll(q,-1)).as_matrix()
    a[:3,3]=t
    return a


def nu():
    read=lambda n:json.loads((NUS/'v1.0-mini'/(n+'.json')).read_text())
    scenes={r['token']:r for r in read('scene')}
    samples={r['token']:scenes[r['scene_token']]['name'] for r in read('sample')}
    poses={r['token']:transform(r['rotation'],r['translation']) for r in read('ego_pose')}
    cal={r['token']:r for r in read('calibrated_sensor')}
    groups=defaultdict(list)
    for r in read('sample_data'):
        if r['fileformat']!='jpg':continue
        key=samples[r['sample_token']],r['filename'].split('/')[1]
        assert (NUS/r['filename']).is_file()
        groups[key].append(r)
    for s in sorted(scenes.values(),key=lambda r:r['name']):
        name=s['name']
        split='val' if name=='scene-0796' else 'test' if name>='scene-0916' else 'train'
        cams=[]
        origin=None
        for channel in NAMES:
            seq=sorted(groups[name,channel],key=lambda r:r['timestamp'])
            r=seq[0]
            assert all(x['calibrated_sensor_token']==r['calibrated_sensor_token'] for x in seq)
            intr=cal[r['calibrated_sensor_token']]
            mat=np.asarray(intr['camera_intrinsic'])
            k=[mat[0,0]*W/r['width'],mat[1,1]*H/r['height'],(mat[0,2]+.5)*W/r['width'],(mat[1,2]+.5)*H/r['height']]
            pose=np.array([poses[x['ego_pose_token']] for x in seq]) @ transform(intr['rotation'],intr['translation'])
            if origin is None:origin=pose[0,:3,3].copy()
            pose[:,:3,3]-=origin
            cams.append(dict(channel=channel,K=k,pose=pose.tolist(),ts=[int(r['timestamp'])*1000 for r in seq],
                             key=[i for i,r in enumerate(seq) if r['is_key_frame']],files=[r['filename'] for r in seq],crop=None))
        yield dict(name=name,split=split,log=s['log_token'],cams=cams)


def av_pose(row):
    return transform([row[k] for k in ['qw','qx','qy','qz']],[row[k] for k in ['tx_m','ty_m','tz_m']])


def av2():
    intr,ext=[{r['sensor_name']:r for r in feather.read_table(AV/'calibration'/(n+'.feather')).to_pylist()}
              for n in ['intrinsics','egovehicle_SE3_sensor']]
    poses=feather.read_table(AV/'city_SE3_egovehicle.feather').to_pylist()
    stamp=np.array([r['timestamp_ns'] for r in poses])
    world=np.array([av_pose(r) for r in poses])
    world[:,:3,3]-=world[0,:3,3].copy()
    cams=[]
    for cam in RING:
        paths=sorted((AV/'sensors/cameras'/cam).glob('*.jpg'))
        ts=np.array([int(p.stem) for p in paths])
        inds=np.abs(ts[:,None]-stamp).argmin(1)
        assert np.abs(ts-stamp[inds]).max()<100000
        q=intr[cam]
        w,h=q['width_px'],q['height_px']
        ch=round(w*H/W)
        y=(h-ch)//2
        k=[q['fx_px']*W/w,q['fy_px']*H/ch,(q['cx_px']+.5)*W/w,(q['cy_px']+.5-y)*H/ch]
        cams.append(dict(channel=cam,K=k,pose=(world[inds]@av_pose(ext[cam])).tolist(),ts=ts.tolist(),
                         key=list(range(9,len(paths),10)),files=[str(p.relative_to(AV)) for p in paths],
                         crop=[y,y+ch],radial=[q['k1'],q['k2'],q['k3']]))
    return dict(name='av2',log=AV.name,split='external',cams=cams)


def image(meta,cam,i):
    c=meta['cams'][cam]
    path=(AV if meta['name']=='av2' else NUS)/c['files'][i]
    frame=cv2.imread(str(path))
    assert frame is not None,path
    if c['crop']:frame=frame[slice(*c['crop'])]
    return cv2.resize(frame,(W,H),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()


if __name__=='__main__':
    scenes=list(nu())+[av2()]
    logs=defaultdict(set)
    for s in scenes:
        logs[s['log']].add(s['split'])
        print(s['name'],s['split'],[len(a['ts']) for a in s['cams']])
        for c in s['cams']:assert np.all(np.diff(c['ts'])>0)
    assert all(len(v)==1 for v in logs.values())
    save('rigs',scenes)

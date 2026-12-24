"""Select disjoint trips and prepare a small real-road supervision and audit set."""
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
import cv2
from mid_data import DIR,K,extract,real,real_poses
from v2_data import project
from v3_demo import depth_model
from v3_model import V2
ROOT=V2.parent/'mid_v5'
cv2.setNumThreads(1)


def clips():
    old=json.loads((DIR/'pairs.json').read_text())
    exclude={r['group'] for r in old}|{r['group'] for r in json.loads((V2/'clips/manifest.json').read_text())}
    roads=sorted([r for r in old if r['id'].startswith('road_')],key=lambda r:r['id'])
    for r in roads:
        data=torch.load(DIR/'pairs'/(r['id']+'.pt'),mmap=True,weights_only=True)
        yield r['id'],r['group'],r['split'],data['src'].numpy(),data['src_pose'].numpy()
    root=Path(roads[0]['video']).parents[3]
    folders=sorted(d for d in root.glob('Chunk_*/*') if '|' in d.name and d.name not in exclude)
    np.random.default_rng(28641).shuffle(folders)
    count=0
    for folder in folders:
        files=sorted(folder.glob('*/video.hevc'))
        if not files or folder.name in exclude:continue
        try:
            pose,t=real_poses(files[0])
            if not .55<pose[-1,2,3]<12:continue
            src,_,pose,_,_=real(dict(video=str(files[0])))
        except (OSError,ValueError,AssertionError):continue
        yield f'audit_{count:02}',folder.name,('test' if count<12 else 'confirm'),src,pose
        exclude.add(folder.name)
        count+=1
        if count>=24:break
    assert count==24,count


if __name__=='__main__':
    model=depth_model()
    records=[]
    previews=[]
    for name,group,split,src,pose in clips():
        r=dict(id=name,group=group,split=split,K=list(K),source_sha256=hashlib.sha256(src.tobytes()).hexdigest())
        records.append(r)
        path=ROOT/'real'/(name+'.pt')
        if not path.exists():
            _,z=extract(model,src,K)
            uv,zt=project(z,K)
            d=dict(src=src,z=z,uv=uv,z_target=zt,src_pose=pose)
            torch.save(dict(meta=r,**{k:torch.from_numpy(a) for k,a in d.items()}),path.with_suffix('.part'))
            path.with_suffix('.part').replace(path)
        else:assert torch.load(path,mmap=True,weights_only=True)['meta']==r
        print(name,split)
        frame=cv2.resize(src[4],(208,128),interpolation=cv2.INTER_AREA)
        canvas=np.zeros((148,208,3),'uint8')
        canvas[20:]=frame
        for x in range(0,208,20):
            cv2.line(canvas,(x,20),(x,24),(255,160,0),1)
            cv2.line(canvas,(x,146),(x,147),(255,160,0),1)
        cv2.putText(canvas,name,(4,15),0,.44,(255,255,255),1,cv2.LINE_AA)
        previews.append(canvas)
    assert len(set(r['group'] for r in records))==len(records)==60
    for i in range(3):
        img=np.vstack([np.hstack(previews[j:j+4]) for j in range(24*i,min(24*(i+1),len(previews)),4)])
        cv2.imwrite(str(ROOT/f'real{i}.png'),img[:,:,::-1])
    (ROOT/'real.json').write_text(json.dumps(records,indent=2))
    print('complete')

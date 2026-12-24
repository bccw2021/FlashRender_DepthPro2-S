"""Additional disjoint comma2k19 trips. No synthetic targets for real video."""
from pathlib import Path
import json
import hashlib
import cv2
import torch
import numpy as np
from mid_data import DIR,K,real,real_poses
from v5_real import V2
from v3_demo import depth_model
from v2_data import project
from v6_diagnose import V5,ROOT
from v6_data import predict


def sample():
    old=json.loads((DIR/'pairs.json').read_text())
    exclude={r['group'] for r in old+json.loads((V5/'real.json').read_text())+json.loads((V2/'clips/manifest.json').read_text())}
    root=Path(next(r['video'] for r in old if r['id'].startswith('road_'))).parents[3]
    folders=sorted(d for d in root.glob('Chunk_*/*') if '|' in d.name and d.name not in exclude)
    np.random.default_rng(5867).shuffle(folders)
    count=0
    for folder in folders:
        if folder.name in exclude:continue
        files=sorted(folder.glob('*/video.hevc'))
        if not files:continue
        try:
            pose,t=real_poses(files[0])
            if not .5<pose[-1,2,3]<13:continue
            src,_,pose,_,_=real(dict(video=str(files[0])))
        except (OSError,ValueError,AssertionError):continue
        yield dict(id=f'trip_{count:02}',group=folder.name,K=list(K),split='train' if count<48 else 'test',
                   source_sha256=hashlib.sha256(src.tobytes()).hexdigest()),src,pose
        exclude.add(folder.name)
        count+=1
        if count==60:return
    raise RuntimeError(f'only {count} eligible trips')


def main():
    model=depth_model()
    rows=[]
    sheet=[]
    for i,(r,src,pose) in enumerate(sample()):
        path=ROOT/'real'/(r['id']+'.pt')
        if not path.exists():
            z=predict(model,r,src)
            uv,zt=project(z,K)
            obs=dict(src=src,src_pose=pose,z=z,uv=uv,z_target=zt)
            torch.save(dict(meta=r,**{k:torch.from_numpy(a) for k,a in obs.items()}),path.with_suffix('.part'))
            path.with_suffix('.part').replace(path)
        else:assert torch.load(path,mmap=True,weights_only=True)['meta']==r
        rows.append(r)
        canvas=np.zeros((148,208,3),np.uint8)
        canvas[20:]=cv2.resize(src[4],(208,128),interpolation=cv2.INTER_AREA)
        cv2.putText(canvas,r['id'],(4,14),0,.45,(255,255,255),1)
        for x in range(0,208,20):cv2.line(canvas,(x,20),(x,24),(240,190,0),1)
        sheet.append(canvas)
        if (i+1)%12==0:
            grid=np.vstack([np.hstack(sheet[j:j+4]) for j in range(0,12,4)])
            cv2.imwrite(str(ROOT/f'real{i//12}.png'),grid[:,:,::-1])
            sheet=[]
            print(i+1)
    (ROOT/'real.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':main()

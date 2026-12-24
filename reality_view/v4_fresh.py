"""New simulator seeds held out from development. Report all clips without selection."""
import json
import hashlib
import ctypes as ct
import numpy as np
import torch
from v3_demo import depth_model
from v4_network import V3
from v4_render import ROOT,prepare,inputs,models,byte,Detail,load
from v3_model import model,features,V2
from v3_metrics import scores
import v3_data
from v2_data import pair,project,DELTA,true_disoccluded
from mid_data import extract


def scenes():
    for seed in range(92300,92332):
        rng=np.random.default_rng(seed)
        f=float(rng.uniform(288,358))
        lateral=seed>=92316
        meta=dict(seed=seed,frames=9,id='new_'+str(seed),K=[f,f,208.,128.],height=1.5,pitch=10.,
                  speed=float(rng.uniform(.5,3.1) if lateral else rng.uniform(3,13)))
        if lateral:
            vel=float(rng.uniform(5,11))*(-1 if seed%2 else 1)
            meta.update(velocity=vel,center=float(-.2*vel+rng.uniform(-1.45,1.45)),distance=float(rng.uniform(4.7,9.2)))
            a=v3_data.pair(meta)
        else:
            src,tgt,p,q=pair(meta)
            pose=np.tile(np.eye(4),(9,1,1))
            pose[:,2,3]=np.arange(9)*meta['speed']/20
            a=dict(src=src,target=tgt,src_pose=pose,tgt_pose=pose@DELTA,occluded=true_disoccluded(meta,p,q))
        yield meta,a


@torch.inference_mode()
def test():
    vehicle=ct.CDLL(str(V3/'crossing.so')).crossing
    arr=np.ctypeslib.ndpointer
    vehicle.argtypes=[ct.c_int,ct.c_int,ct.c_float,ct.c_int]+[ct.c_float]*7+[arr('uint8'),arr('float32'),arr('uint8')]
    vehicle.restype=None
    v3_data.VEHICLE=vehicle
    rows=[]
    previous=json.loads((V2/'pairs.json').read_text())+json.loads((V3/'cross.json').read_text())
    seen={r['source_sha256'] for r in previous}
    seeds={r['seed'] for r in previous}
    depth=depth_model()
    motion,detail=models()
    v3=model()
    first=load(Detail(),'detail')
    for r,a in scenes():
        key=hashlib.sha256(a['src'].tobytes()).hexdigest()
        assert key not in seen and r['seed'] not in seeds
        seen.add(key)
        seeds.add(r['seed'])
        _,z=extract(depth,a['src'],r['K'])
        uv,zt=project(z,r['K'])
        a.update(z=z,uv=uv,z_target=zt)
        d={k:torch.from_numpy(x) for k,x in a.items()}
        obs=inputs(d)
        c=prepare(motion,obs,r['K'])
        out=dict(v3=byte(v3(features(obs,r['K']))).numpy(),
                 initial=byte(first(prepare(motion,obs,r['K'],refine=False))).numpy(),
                 v4=byte(detail(c)).numpy())
        known=byte(c['known']).numpy()
        valid=c['valid'][:,0].cpu().numpy()
        meta=dict(meta=r,source_hash=key,group='cross' if 'velocity' in r else 'avenue',scores={})
        for k,v in out.items():
            assert np.array_equal(known[valid],v[valid])
            meta['scores'][k]=scores(v,a['target'],d,dict(valid=valid,history=c['age'].cpu().numpy()>0),True)
        rows.append(meta)
        print(r['id'],[round(x['hole'],3) for x in meta['scores'].values()])
    stats={}
    for group in ('avenue','cross'):
        select=[item['scores'] for item in rows if item['group']==group]
        stats[group]={m:{k:float(np.mean([s[m][k] for s in select if s[m][k] is not None]))
                         for k in select[0][m]} for m in select[0]}
    (ROOT/'independent.json').write_text(json.dumps(dict(rows=rows,groups=stats),indent=2,allow_nan=False))
    print('complete')


if __name__=='__main__':test()

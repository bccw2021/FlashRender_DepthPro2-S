"""Render contiguous camera triplets and cache fixed V6 and V7 baselines."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import torch
from time import monotonic
from v8_common import *
from v7_sim import render,BASELINE
from v7_net import network,tensor,byte
from v7_project import primary,warp,encode
from v6_common import dataset,manifest,read
from v6_engine import models,Scene,prepare,inputs
from v6_data import predict,depth_model,pair
from v2_data import project
from camera import offset


def schedule():
    jobs=[r for r in dataset('train') if int(r['id'].split('_')[1])<24]
    jobs+=dataset('val')+dataset('test')+manifest('confirm')
    for i in range(16):
        key=310000+i
        rng=np.random.default_rng(key)
        cars=[]
        for j in range(2 if i%2 else 1):
            v=rng.uniform(3.1,5.8)*(-1 if (i+j)%2 else 1)
            cars.append([v,-v*rng.uniform(.58,.92)-v*.33*j,rng.uniform(5.2,7.7)+j*3.8,0.,4])
        speed=rng.uniform(.7,1.8)
        if i%4<2:cars.append([.12,rng.uniform(-2,2),14.,speed+.65,3])
        f=rng.uniform(290,366)
        jobs.append(dict(id=f'long_{i:03d}',frames=41,seed=key,K=[f,f,W/2,H/2],
                         speed=speed,split='long',group='long',height=1.5,pitch=10.,cars=cars))
    return jobs


def raw(r):
    if r['split']=='long':
        d=pair(r)
    else:
        d=None
    side=[render(r,x,r['frames']) for x in (-BASELINE,BASELINE)]
    return side,d


@torch.inference_mode()
def cache(r,side,rawdata):
    k=r['K']
    n=r['frames']
    name=r['id']
    if rawdata is None:d=read(r)
    else:
        z=predict(depth,r,rawdata['src'])
        uv,zt=project(z,k)
        d={a:torch.from_numpy(v) for a,v in dict(rawdata,z=z,uv=uv,z_target=zt).items()}
    known=r['split'] in ('test','confirm')
    if known:
        with np.load(V7/'eval'/(name+'.npz')) as a:
            v6,v7=a['base'],a['joint']
    else:
        state=Scene()
        base=[]
        for i in range(n):
            p,_=prepare(nets,inputs(d,slice(i,i+1)),k,state)
            base.append(byte(nets[-1].stream(p,state)[0])[0])
        v6=np.stack(base)
    z=[predict(depth,r,frames) for frames in side]
    dest=offset(1.5,10.)
    feats=[]
    poses=d['src_pose'].numpy()
    for i in range(n):
        aux=[]
        for j,x in enumerate((-BASELINE,BASELINE)):
            p=np.eye(4)
            p[0,3]=x
            aux.append(warp((side[j][i],z[j][i],k,p),k,dest))
        feats.append(encode(primary(v6[i],d['z_target'][i].numpy()),aux,[0,0,0],True))
    feats=np.stack(feats)
    holes=feats[...,4]==0
    support=holes&((feats[...,11]>0)|(feats[...,18]>0))
    if known:
        for i,row in enumerate(feats):
            assert np.array_equal(row,np.load(V7/'pairs'/f'sim_{name}_{i:02d}_x.npy')),(name,i)
    else:v7=np.concatenate([byte(fusion(tensor(part))[0]) for part in np.array_split(feats,(n+7)//8)])
    assert np.array_equal(v6[~support],v7[~support])
    labels=dict(target=d['target'].numpy(),body=d['target_instances'].numpy()>0,goal_z=d['goal_z'].numpy())
    write(ROOT/'data'/(name+'.truth.npz'),**labels)
    write(ROOT/'data'/(name+'.src.npz'),rgb=np.stack([d['src'].numpy()]+side,1),pose=poses,
          z=np.stack([d['z'].numpy()]+z,1).clip(.5,180).astype('float16'),
          v6=v6,v7=v7,hole=holes,side=support)


if __name__=='__main__':
    depth=depth_model()
    nets=models()
    fusion=network('joint')
    jobs=schedule()
    assert len(set(r['seed'] for r in jobs))==len(jobs)
    save('schedule',jobs)
    pending=[r for r in jobs if not (ROOT/'data'/(r['id']+'.src.npz')).exists()]
    start=monotonic()
    print('pending',len(pending))
    with ThreadPoolExecutor(max_workers=4) as pool:
        queue=deque(pool.submit(raw,r) for r in pending[:5])
        for j,r in enumerate(pending):
            data=queue.popleft().result()
            if j+5<len(pending):queue.append(pool.submit(raw,pending[j+5]))
            cache(r,*data)
            if j%10==0:print(j,r['id'],round(monotonic()-start,1))
    print('complete',len(jobs))

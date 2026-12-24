"""Causal V5 interventions, measured on the unchanged A holes and target actors."""
import json
import cv2
import numpy as np
import torch
from v4_labels import render as avenue
from v5_extra import render
from v2_data import project
from v5_evaluate import inputs, data, models, Scene, candidates, byte, ROOT as V5

ROOT=V5.parent/'mid_v6'
MODES='ABCDE'


def ground(r,d):
    t=np.arange(r['frames'])/20.
    rgb,z,instances=render(r,t,0,0)
    assert np.array_equal(rgb,d['src'].numpy()) and np.array_equal(instances,d['instances'].numpy())
    v=np.zeros((*z.shape,2),'int8')
    m=np.zeros_like(instances)
    for i,s in enumerate(t):
        avenue(416,256,r['K'][0],r['seed'],s,r['speed'],0,0,np.empty_like(rgb[i]),
               np.empty_like(z[i]),m[i],v[i])
    m[instances>0]=4
    vel=v.astype('float32')/8
    for j,(vx,_,_) in enumerate(r.get('cars',[]),1):
        vel[instances==j]=(vx,0)
    vel[m<3]=0
    truth=np.concatenate([(m>=3)[...,None],vel,(m==4)[...,None]],-1)
    uv,dest=project(z,r['K'])
    exact=inputs(d)
    exact.update(z=torch.from_numpy(z),uv=torch.from_numpy(uv),z_target=torch.from_numpy(dest))
    return exact,torch.from_numpy(truth[:,1::2,1::2]).cuda().permute(0,3,1,2)


class Intervention(Scene):
    def __init__(self,mode,truth):
        super().__init__()
        self.mode=mode
        self.truth=truth

    def instances(self,*args):
        fields,ids,rows=super().instances(*args)
        oracle=self.truth[self.step:self.step+1]
        if self.mode in 'CE':
            fields[:,0]=oracle[:,0]
            fields[:,3]=oracle[:,3]
        if self.mode in 'DE':
            fields[:,1:3]=oracle[:,1:3]
        return fields,ids,rows


def score(y,ref,hole,body,valid):
    error=y.astype('int16')-ref
    mae=np.abs(error).mean(-1)
    dt=np.abs(np.diff(error,axis=0)).mean(-1)
    mask=body&hole
    return dict(hole=float(mae[hole].mean()),body=float(mae[mask].mean()) if mask.any() else None,
                dt=float(dt[hole[1:]|hole[:-1]].mean()),global_mae=float(mae.mean()),
                coverage=float(valid.mean()),recovered=float(valid[hole].mean()))


@torch.inference_mode()
def run(nets,r):
    name=r['id']
    d=data(r)
    exact,truth=ground(r,d)
    target=d['target'].numpy()
    body=d['target_instances'].numpy()>0 if 'target_instances' in d else np.zeros_like(d['z'].numpy(),bool)
    with np.load(V5/'eval'/(name+'.npz')) as f:
        hole=~f['valid']
        baseline=f['v5']
    out={}
    previews=[d['src'].numpy(),target]
    for mode in MODES:
        state=Intervention(mode,truth)
        source=exact if mode in 'BE' else inputs(d)
        seq,valid=[],[]
        for i in range(r['frames']):
            f,m,_=candidates(nets,inputs(source,slice(i,i+1)),r['K'],state)
            seq.append(byte(nets[2](f,m))[0].numpy())
            valid.append(m[0,0].cpu().numpy())
        y=np.stack(seq)
        if mode=='A':assert np.array_equal(y,baseline),name
        out[mode]=score(y,target,hole,body,np.stack(valid))
        previews.append(y)
    i=r['frames']//2
    if name in ('hold_00','hold_16','hold_32','hold_33'):
        imgs=[]
        for label,p in zip(['RGB','High GT','A : V5','B : depth','C : mask','D : motion','E : combined'],previews):
            im=p[i].copy()
            cv2.putText(im,label,(8,22),0,.58,(255,255,255),2,cv2.LINE_AA)
            imgs.append(im)
        imgs.append(np.repeat((hole[i]*255).astype('uint8')[...,None],3,2))
        grid=np.vstack([np.hstack(imgs[:4]),np.hstack(imgs[4:])])
        cv2.imwrite(str(ROOT/'diag'/(name+'.png')),grid[:,:,::-1])
    return dict(name=name,group=r['group'],metrics=out)


def main():
    nets=models()
    rows=[]
    records=json.loads((V5/'extra.json').read_text())
    for r in sorted(records,key=lambda r:-r['seed']):
        path=ROOT/'diag'/(r['id']+'.json')
        if not path.exists():path.write_text(json.dumps(run(nets,r),allow_nan=False))
        rows.append(json.loads(path.read_text()))
        if len(rows)%4==0:print(len(rows),r['id'])
    groups={}
    for group in ('new_street','new_cross','new_multi'):
        subset=[r['metrics'] for r in rows if r['group']==group]
        groups[group]={key:{k:float(np.mean([r[key][k] for r in subset if r[key][k] is not None]))
                            for k,val in subset[0][key].items() if val is not None} for key in MODES}
        print(group,{k:[round(s.get(x,0),3) for x in ('hole','body','dt','global_mae')] for k,s in groups[group].items()})
    (ROOT/'diagnosis.json').write_text(json.dumps(dict(groups=groups,rows=rows),indent=2,allow_nan=False))
    print('complete')


if __name__=='__main__':main()

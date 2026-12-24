"""Evaluate in a fixed pixel domain and keep every decoded output for inspection."""
import csv
from collections import defaultdict
import hashlib
import time
import torch
from v7_common import *
from v7_net import STAGES,network,fetch,byte,simple,active

METHODS=('base','project','sim','real','left','right','joint')


def cases():
    result=defaultdict(list)
    for domain in ('real','sim'):
        for r in load(domain):
            if r['split'] in ('train','val'):continue
            result[r['scene']+('_'+str(r['cam']) if domain=='real' else '')].append(r)
    return result


def partition(r):
    if r['domain']=='real':return 'av2' if r['split']=='external' else 'nu'
    return 'sim_'+r['split']


def loadx(rows):
    return np.stack([np.load(ROOT/'pairs'/(r['id']+'_x.npy')) for r in rows])


def loady(rows):
    return np.stack([np.load(ROOT/'pairs'/(r['id']+'_y.npy')) for r in rows])


def infer(nets,x):
    # Labels and true geometry cannot be passed here.
    ans=dict(base=x[:,:3],project=simple(x))
    for key,net in nets.items():
        y,w=net(x)
        ans[key]=y
        if key=='joint':weights=w
    for name,start in [('left',14),('right',7)]:
        one=x.clone()
        one[:,start:start+7]=0
        ans[name]=nets['joint'](one)[0]
    pred={k:byte(v) for k,v in ans.items()}
    pred['weights']=byte(weights)
    return pred


def regions(rows,x):
    valid=x[:,:,:,4]>0
    left=x[:,:,:,11]>0
    right=x[:,:,:,18]>0
    support=left|right
    masks=dict(all=np.ones_like(valid),aux=support,hole=~valid,new=support&~valid,both=left&right)
    if rows[0]['domain']=='sim':
        d=torch.load(V6/'data'/(rows[0]['scene']+'.pt'),mmap=True,weights_only=True)
        masks['body']=~valid&(d['target_instances'].numpy()>0)
    return masks


def score(y,target,masks):
    err=y.astype('int16')-target
    dist=np.abs(err).sum(-1)
    out={k:int(dist[m].sum()) for k,m in masks.items()}
    if 'body' in masks:
        h=masks['hole']
        dt=np.abs(np.diff(err,axis=0)).sum(-1)
        out['dt']=int(dt[h[1:]|h[:-1]].sum())
    return out


def summarize(batch):
    keys=batch[0]['denom']
    denom={k:sum(row['denom'][k] for row in batch) for k in keys}
    methods={m:{k:sum(r['num'][m][k] for r in batch)/(3*n) if n else None for k,n in denom.items()}
             for m in METHODS}
    return dict(clips=len(batch),frames=sum(r['n'] for r in batch),denom=denom,methods=methods,
                coverage=denom['new']/max(denom['hole'],1),fraction=denom['aux']/denom['all'])


@torch.inference_mode()
def main():
    nets={k:network(k) for k in STAGES}
    report={}
    start=time.monotonic()
    for idx,(name,rows) in enumerate(cases().items(),1):
        parts=[infer(nets,fetch(rows[j:j+8],'x')) for j in range(0,len(rows),8)]
        fields={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
        x=loadx(rows)
        masks=regions(rows,x)
        real=rows[0]['domain']=='real'
        locked=~masks['aux'] if real else ~masks['new']
        ref=fields['base'][locked]
        for k in METHODS:assert np.array_equal(fields[k][locked],ref),(name,k)
        np.savez(ROOT/'eval'/(name+'.npz'),**fields)
        # Load held-out labels only after inference is finished.
        target=loady(rows)
        denom={k:int(m.sum()) for k,m in masks.items()}
        if not real:
            with np.load(V6/'eval'/(name+'.npz')) as old:
                assert np.array_equal(old['v6'],fields['base'])
                assert np.array_equal(old['valid'],~masks['hole'])
            h=masks['hole']
            denom['dt']=int((h[1:]|h[:-1]).sum())
        nums={m:score(fields[m],target,masks) for m in METHODS}
        report[name]=dict(n=len(rows),partition=partition(rows[0]),scene=rows[0]['scene'],group=rows[0].get('group'),
                          denom=denom,num=nums,sha256=hashlib.sha256(fields['joint'].tobytes()).hexdigest())
        if idx%10==0:print(idx,name,round(time.monotonic()-start,1))
    groups={g:summarize([r for r in report.values() if r['partition']==g]) for g in ('nu','av2','sim_test','sim_confirm')}
    scenes={scene:summarize([r for r in report.values() if r['scene']==scene]) for scene in
            sorted({r['scene'] for r in report.values() if r['partition']=='nu'})}
    for g in ('street','single','dual','crowd','passing','near'):
        scenes[g]=summarize([r for r in report.values() if r['group']==g])
    save('metrics',dict(groups=groups,scenes=scenes,rows=report))
    with (ROOT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,['clip','split','method','frames','all','aux','hole','new','both','body','dt'])
        writer.writeheader()
        for k,r in report.items():
            for m,scores in summarize([r])['methods'].items():
                writer.writerow(dict(clip=k,split=r['partition'],method=m,frames=r['n'],**scores))
    for g,v in groups.items():
        print(g,v['frames'],round(v['coverage'],4),
              {k:[round(s[a],3) if s.get(a)!=None else None for a in ['all','aux','hole','new','body','dt']] for k,s in v['methods'].items()})
    print('complete')


if __name__=='__main__':main()

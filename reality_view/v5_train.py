"""Temporal refinement on simulated pairs. Only the 5-way selector is trainable."""
import json
import random
import time
import torch
from safetensors.torch import save_file
from v5_engine import ROOT,models,candidates,inputs
from v3_train import samples,scene,rgb,l1

OUT=ROOT/'weights'


def objective(nets,r):
    d=scene(r)
    f,valid,_=candidates(nets,inputs(d),r['K'],mode='training')
    out=nets[2](f,valid)
    e=out-rgb(d['target'])
    holes=(~valid).float()
    foto=l1(e,holes)
    dt=l1(e.diff(dim=0),torch.maximum(holes[1:],holes[:-1]))
    edge=l1(e.diff(dim=2),torch.maximum(holes[:,:,1:],holes[:,:,:-1]))+l1(e.diff(dim=3),torch.maximum(holes[:,:,:,1:],holes[:,:,:,:-1]))
    ghost=e.new_zeros(())
    if 'ghost' in d:
        ghost=l1(e,holes*d['ghost'].cuda()[:,None])
    loss=foto+.88*dt+.17*edge+.42*ghost
    return loss,torch.stack([loss,foto,dt,edge,ghost]).detach()*255


if __name__=='__main__':
    torch.manual_seed(937)
    val,train,_=samples()
    random.Random(265).shuffle(train)
    nets=models(train=True)
    net=nets[2]
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.001,fused=True)
    print('steps',len(train),'parameters',sum(p.numel() for p in net.parameters()))
    start=time.monotonic()
    best=1e12
    with (OUT/'temporal.jsonl').open('w') as log:
        for step,r in enumerate(train,1):
            assert r['split']=='train'
            opt.param_groups[0]['lr']=.0012*(1-.9*step/len(train))
            opt.zero_grad(set_to_none=True)
            loss,a=objective(nets,r)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rec=dict(step=step,id=r['id'],loss=loss.item())
            if step%314==0:
                net.eval()
                with torch.no_grad():
                    v=torch.stack([objective(nets,x)[1] for x in val]).mean(0).tolist()
                rec['validation']=dict(zip(('score','hole','dt','edge','risk_half'),v))
                print('validation',step,rec['validation'])
                if v[0]<best:
                    best=v[0]
                    save_file({k:p.contiguous() for k,p in net.state_dict().items()},OUT/'temporal.safetensors',
                              metadata=dict(step=str(step),score=str(best)))
                net.train()
            log.write(json.dumps(rec)+'\n')
            if step%100==0 or step in (1,5,1256):
                print(step,r['id'],round(loss.item(),5),round(time.monotonic()-start,2))
                log.flush()
    print('complete')

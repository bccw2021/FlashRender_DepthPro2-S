"""Small single-update student of the V13 four-step teacher, with a MeanFlow auxiliary."""
import argparse
import copy
import random
import time
import torch
from safetensors.torch import save_file
from mid_cache import save as checkpoint,DT
from mid_model import loss_fn
from v12_vision import read,sha
from v13_pairs import load,save,OUT
from v13_model import models,restore,example,compose,sample
from v13_train import errors


def field(pipe,c,res,x,t):
    # r=0 is the clean endpoint. The Stage 3 model clamps r to the trained floor.
    tt=torch.tensor([t*1000.],device='cuda',dtype=torch.float32)
    with torch.autocast('cuda',dtype=DT):
        return pipe.model_fn(dit=pipe.dit,latents=x.to(DT),timestep=tt,
                             timestep_r=torch.zeros_like(tt),geo_residual=res,**c)[0].float()


def meanflow(pipe,c,res,noise,target,t):
    """Self-consistency along a paired teacher/noise interpolation, r=0.
    u(x_t,t,0) + t d/dt u(x_t,t,0) = d/dt x_t. Stop-gradient on the derivative.
    """
    v=noise.float()-target.float()
    x=target.float()+t*v
    eps=.04
    # Central difference over a wider interval than BF16 rounding error.
    with torch.no_grad():
        slope=(field(pipe,c,res,x+eps*v,t+eps)-field(pipe,c,res,x-eps*v,t-eps))/(2*eps)
    pred=field(pipe,c,res,x,t)
    return (pred+t*slope.detach()-v).square().mean()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--resume',action='store_true')
    optargs=ap.parse_args()
    torch.manual_seed(1310)
    rows=load('pairs')
    training=load('train')
    assert len(training['steps'])==48 and training['best']['sha256']==sha(OUT/'weights/motion.safetensors')
    assert training['links']['pairs']==sha(OUT/'pairs.json')
    train=[r for r in rows if r['split']=='train' and r['group'] in ('cam00','cam02','cam04','cam06')]
    train.extend([r for r in rows if r['domain']=='road' and r['split']=='train'][:4])
    assert len(train)==24
    random.Random(1310).shuffle(train)
    val=[r for r in rows if r['split']=='val']
    assert len(val)==6
    bundle=models()
    pipe=bundle[0]
    teacher=restore('motion')
    net=copy.deepcopy(teacher).requires_grad_().train()
    net.rgb.requires_grad_(False)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00045,weight_decay=.01)
    path=OUT/'weights/single.safetensors'
    last=OUT/'student_last.pt'
    state=dict(train=[r['id'] for r in train],val=[r['id'] for r in val],
               teacher=training['best']['sha256'],params=sum(p.numel() for p in net.parameters() if p.requires_grad),
               steps=[],trace=[])
    if optargs.resume:
        ck=read(last)
        assert state['teacher']==ck['state']['teacher'] and state['train']==ck['state']['train']
        state=ck['state']
        net.load_state_dict(ck['net'])
        opt.load_state_dict(ck['opt'])
        del ck

    def persist():
        checkpoint(dict(net=net.state_dict(),opt=opt.state_dict(),state=state),last)
        save('distill',state)

    @torch.no_grad()
    def validate(step):
        net.eval()
        scores={}
        for r in val:
            data,labels=example(bundle,r)
            c,res,_=compose(data,net)
            z=sample(pipe,c,res,0,1)
            _,scores[r['id']]=errors(pipe,z,labels)
        avg={k:sum(s[k] for s in scores.values())/len(val) for k in next(iter(scores.values()))}
        print('val',step,avg)
        state['trace'].append(dict(step=step,**avg,per_clip=scores))
        if step and ('best' not in state or avg['score']<state['best']['score']):
            save_file(net.state_dict(),path,metadata=dict(step=str(step)))
            state['best']=dict(step=step,**avg,sha256=sha(path))
        persist()
        net.train()

    if not state['trace']:validate(0)
    for i in range(len(state['steps']),len(train)):
        start=time.monotonic()
        r=train[i]
        data,labels=example(bundle,r)
        goal,w,_,_=labels
        seed=131000+i
        with torch.no_grad():
            ct,res,_=compose(data,teacher)
            target=sample(pipe,ct,res,seed,4)
            noise=pipe.generate_noise(ct['y'].shape,seed=seed,rand_device='cpu')
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.00045*(1-.75*i/len(train))
        c,res,_=compose(data,net)
        z=sample(pipe,c,res,seed,1)
        imitation=(z.float()-target.float()).square().mean()
        supervised=loss_fn(z,goal,w)
        loss=imitation+.2*supervised
        mf=None
        if i%3==2:
            mf=meanflow(pipe,c,res,noise,target,random.Random(seed).uniform(.55,.95))
            loss=loss+.05*mf
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if i==0:
            assert grad>0 and not any(p.grad is not None for p in teacher.parameters())
        opt.step()
        row=dict(step=i+1,id=r['id'],imitation=imitation.item(),supervised=supervised.item(),
                 meanflow=None if mf is None else mf.item(),grad=float(grad),seconds=round(time.monotonic()-start,2))
        state['steps'].append(row)
        print(row)
        del z,c,loss,data,labels,supervised,imitation,mf
        if (i+1)%8==0:validate(i+1)
        elif (i+1)%4==0:persist()
    print('complete',state['best'])


if __name__=='__main__':main()

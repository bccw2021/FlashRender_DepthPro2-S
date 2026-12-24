"""Continue V12 with aligned feature residuals and visible frame-difference supervision."""
import argparse
import random
import time
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from mid_cache import save as checkpoint
from mid_model import loss_fn
from v12_vision import sha,WEIGHTS,read
from v13_pairs import OUT,load,save
from v13_model import MotionAdapter,models,example,compose,sample,decode


def mean(x,w):
    return (x*w).sum()/(w.sum().clamp_min(1)*x.shape[1])


def errors(pipe,z,labels,aux=None):
    goal,w,rgb,vis=labels
    lat=loss_fn(z,goal,w)
    pred=decode(pipe,z)
    # Only valid intersections contribute to temporal errors. Difference targets
    # preserve genuine motion instead of penalizing every change in the scene.
    both=vis[:,:,1:]*vis[:,:,:-1]
    dt=mean((pred-rgb).diff(dim=2).abs(),both)
    color=mean((pred-rgb).abs(),vis)
    total=lat+.4*color+.8*dt
    details=dict(latent=lat.item(),color=color.item(),temporal=dt.item(),score=total.item())
    if aux is not None:
        hits=F.avg_pool3d(vis,(1,16,16))
        goal_patch=F.avg_pool3d(rgb*vis,(1,16,16))/hits.clamp_min(1e-6)
        local=mean((aux.permute(0,4,1,2,3)-goal_patch).abs(),hits)
        total=total+.025*local
        details['local']=local.item()
    return total,details


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    torch.manual_seed(1302)
    rows=load('pairs')
    train=[r for r in rows if r['split']=='train']
    probe=[r for r in rows if r['split']=='val']
    assert len(train)==48 and len(probe)==6
    random.Random(1302).shuffle(train)
    links=dict(pairs=sha(OUT/'pairs.json'),vision=sha(WEIGHTS/'vision.safetensors'),
               blocks=sha(WEIGHTS/'blocks.safetensors'))
    state=dict(links=links,train=[r['id'] for r in train],val=[r['id'] for r in probe],trace=[],steps=[])
    bundle=models()
    pipe=bundle[0]
    net=MotionAdapter().cuda()
    state['params']=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.01)
    path=OUT/'weights/motion.safetensors'
    last=OUT/'last.pt'
    if args.resume:
        ck=read(last)
        assert ck['state']['links']==links and ck['state']['train']==state['train']
        state=ck['state']
        opt.load_state_dict(ck['opt'])
        net.load_state_dict(ck['net'])
        del ck

    def persist():
        checkpoint(dict(net=net.state_dict(),opt=opt.state_dict(),state=state),last)
        save('train',state)

    @torch.no_grad()
    def validate(step):
        scores={}
        net.eval()
        for r in probe:
            data,labels=example(bundle,r)
            c,res,_=compose(data,net)
            if step==0:
                assert all(torch.equal(c['uve_blocks'][k],v) for k,v in data[2].items())
            z=sample(pipe,c,res,0)
            _,scores[r['id']]=errors(pipe,z,labels)
        result={k:sum(s[k] for s in scores.values())/len(probe) for k in next(iter(scores.values()))}
        print('val',step,result)
        state['trace'].append(dict(step=step,**result,per_clip=scores))
        if step and ('best' not in state or result['score']<state['best']['score']):
            save_file(net.state_dict(),path,metadata=dict(step=str(step)))
            state['best']=dict(step=step,**result,sha256=sha(path))
        persist()
        net.train()

    if not state['trace']:validate(0)
    for i in range(len(state['steps']),len(train)):
        start=time.monotonic()
        r=train[i]
        data,labels=example(bundle,r)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.00055*(1-.78*i/len(train))
        c,res,aux=compose(data,net)
        z=sample(pipe,c,res,130200+i)
        loss,stats=errors(pipe,z,labels,aux)
        if r['domain']=='road':loss=.5*loss
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if i==0:
            assert all(h.weight.grad.norm()>0 for h in net.heads)
            assert not any(p.grad is not None for p in pipe.parameters())
        opt.step()
        row=dict(step=i+1,id=r['id'],**stats,grad=float(norm),seconds=round(time.monotonic()-start,2),
                 GiB=round(torch.cuda.max_memory_allocated()/2**30,2))
        state['steps'].append(row)
        print(row)
        del z,loss,aux,labels,data,c,res
        pipe.vae.model.clear_cache()
        if (i+1)%16==0:validate(i+1)
        elif (i+1)%4==0:persist()
    print('complete',state['best'])


if __name__=='__main__':main()

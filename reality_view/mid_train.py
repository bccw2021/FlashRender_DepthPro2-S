"""Supervised four-step rollout training of the target-view residual only."""
import argparse
import hashlib
import json
import math
import random
import time

import torch

from mid_cache import DIR, save
from mid_model import conditions, load_model, loss_fn, records, rollout


def train(args):
    torch.manual_seed(197)
    rng=random.Random(197)
    all_data=records()
    pool=[r for r in all_data if r['split']=='train']
    rng.shuffle(pool)
    # Predeclared balanced validation probe for early checkpoint selection.
    probe=[r for r in all_data if r['id'] in ('road_00','road_01','sim_010','sim_011')]
    assert len(probe)==4 and all(r['split']=='val' for r in probe)
    pipe=load_model()
    net=pipe.dit.geometry_adapter
    assert all(k.startswith('geometry_adapter.') for k,p in pipe.dit.named_parameters() if p.requires_grad)
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.01)
    out=DIR/args.run
    out.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256((DIR/'pairs.json').read_bytes()).hexdigest()
    start=0
    best=float('inf')
    if args.resume:
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        assert state['manifest']==digest
        for key in ('lr','grad_steps','interval','checkpoint_blocks'):
            if state['args'][key] != getattr(args,key):
                raise ValueError(f'Cannot resume with a different {key}')
        net.load_state_dict(state['adapter'])
        optimizer.load_state_dict(state['optimizer'])
        start=state['step']
        best=state['best']
    elif (out/"last.pt").exists():
        raise ValueError("Choose a new --run or --resume")
    events=out/'history.jsonl'
    if not args.resume:
        events.write_text('')
    elif args.steps <= start:
        raise ValueError(f'Already completed {start} steps. Use a larger --steps to continue.')
    else:
        # A preemption can leave 1-3 log rows after the last atomic optimizer save.
        retained=[]
        for line in events.read_text().splitlines():
            event=json.loads(line)
            if event['event']=='finished' or event.get('step',0)>start:
                break
            retained.append(line)
        events.with_suffix('.partial').write_text('\n'.join(retained)+'\n')
        events.with_suffix('.partial').replace(events)
    def log(**event):
        print(json.dumps(event),flush=True)
        with events.open('a') as f:
            f.write(json.dumps(event)+'\n')

    initial=[p.detach().clone() for p in net.parameters()]
    def snapshot(step):
        return {'adapter':net.state_dict(),'optimizer':optimizer.state_dict(),
                'manifest':digest,'step':step,'best':best,'args':vars(args)}

    @torch.no_grad()
    def validate(step):
        nonlocal best
        net.eval()
        scores={}
        for i,rec in enumerate(probe):
            control,geo,goal,mask=conditions(pipe,rec)
            a=net(*geo)
            z=rollout(pipe,control,a,0)
            if step==0 and i==0:
                zero=rollout(pipe,control,None,0)
                assert a.count_nonzero()==0 and torch.equal(z,zero)
                log(event='zero_equivalence',max_abs=float((z-zero).abs().max()),shape=list(a.shape))
            scores[rec['id']]=float(loss_fn(z,goal,mask))
        val=sum(scores.values())/len(scores)
        if not math.isfinite(val):
            raise ArithmeticError('nonfinite validation')
        if step==0:
            save(snapshot(step),out/'untrained.pt')
        elif val<best:
            best=val
            save(snapshot(step),out/'best.pt')
        log(event='val',step=step,mean=val,examples=scores)
        net.train()

    if not start:
        validate(0)
    for idx in range(start,args.steps):
        step=idx+1
        rec=pool[idx%len(pool)]
        before=time.monotonic()
        control,geo,goal,mask=conditions(pipe,rec)
        optimizer.zero_grad(set_to_none=True)
        a=net(*geo)
        z=rollout(pipe,control,a,19700+step,grad_steps=args.grad_steps,
                  checkpoint_blocks=args.checkpoint_blocks)
        mse=loss_fn(z,goal,mask)
        loss=mse*(.5 if rec['domain']=='road' else 1.)+.001*a.square().mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if step==1:
            assert norm>0 and not any(p.grad is not None for p in pipe.dit.parameters() if not p.requires_grad)
        if step==2:
            assert net.project[1].weight.grad.abs().max()>0
        optimizer.step()
        change=torch.stack([(p.detach()-q).square().sum() for p,q in zip(net.parameters(),initial)]).sum().sqrt()
        log(event='train',step=step,id=rec['id'],domain=rec['domain'],mse=float(mse.detach()),
            grad=float(norm),change=float(change),res_rms=float(a.detach().square().mean().sqrt()),
            seconds=round(time.monotonic()-before,3),GiB=round(torch.cuda.max_memory_allocated()/2**30,2))
        del z,a,loss,mse,goal,control,geo,mask
        if step%args.interval==0 or step==args.steps:
            validate(step)
            save(snapshot(step),out/f'step_{step:04}.pt')
        if step%4==0 or step==args.steps:
            save(snapshot(step),out/'last.pt')
    log(event='finished',steps=args.steps,best=best)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['train','evaluate'])
    p.add_argument('--run',default='mid_v1')
    p.add_argument('--steps',type=int,default=112)
    p.add_argument('--interval',type=int,default=28)
    p.add_argument('--grad-steps',type=int,choices=[1,2,3,4],default=4)
    p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--checkpoint-blocks',action='store_true')
    args=p.parse_args()
    if args.action=='train':
        train(args)
    else:
        from mid_evaluate import evaluate
        evaluate(args)

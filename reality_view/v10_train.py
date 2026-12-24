"""Train for car surfaces, newly vacated pixels and time consistency."""
import random
from time import monotonic
from safetensors.torch import save_file
from v8_train import mean
import torch
from safetensors.torch import load_file
from v9_net import Temporal9,concat_features,source,view
from v10_common import *


def network(train=False):
    net=Temporal9()
    root=V9 if train else ROOT
    net.load_state_dict(load_file(root/'weights/motion.safetensors'))
    return net.to("cuda",memory_format=torch.channels_last).train(train).requires_grad_(train)

STEPS=1440


def batch(r):
    key=r['id']
    with np.load(ROOT/'data'/(key+'.npz')) as a:x=concat_features(source(key),a['full'])
    with np.load(V8/'data'/(key+'.truth.npz')) as a:
        body=a['body']
        left=np.zeros_like(body)
        for j in (1,2,3):left[j:]|=body[:-j]&~body[j:]
        y=np.concatenate([a['target'],body[...,None],left[...,None]],-1)
    return torch.from_numpy(np.concatenate([x,y],-1))


def loss(net,q,i,n,flip=False):
    start=max(0,i-1)
    data=q[i:i+n]
    prev=torch.cat([q[start:start+1,...,:16],data[:-1,...,:16]])
    if flip:data,prev=data.flip(2),prev.flip(2)
    x=view(data[...,:16])
    pred=net(x,view(prev))
    h=x[:,6:7]
    body=h*data[...,19].unsqueeze(1)
    left=h*data[...,20].unsqueeze(1)
    err=pred-view(data[...,16:19])
    edge=mean(err.diff(dim=2),h[:,:,1:])+mean(err.diff(dim=3),h[:,:,:,1:])
    dt=mean(err.diff(dim=0),torch.maximum(h[:-1],h[1:]))
    active=torch.maximum(torch.maximum(h[2:],h[1:-1]),h[:-2])
    dd=mean(err.diff(n=2,dim=0),active)
    return torch.stack([mean(err,h),mean(err,body),mean(err,left),dt,edge,dd])


@torch.inference_mode()
def validate(net,val):
    net.eval()
    stats=torch.stack([loss(net,q.cuda(),0,len(q)) for q in val]).mean(0)*255
    net.train()
    h,b,g,d,e,dd=stats.tolist()
    return dict(hole=h,body=b,vacated=g,dt=d,edge=e,dd=dd,score=h+.6*b+.3*g+3.*d+.55*dd)


if __name__=='__main__':
    torch.manual_seed(912)
    rng=random.Random(913)
    data={r['id']:batch(r) for r in jobs('train')}
    val=[batch(r) for r in jobs('val')]
    keys=list(data)
    net=network(True)
    opt=torch.optim.AdamW(net.parameters(),lr=.00029,weight_decay=.002,fused=True)
    weights=torch.tensor([1.,.68,.36,3.2,.14,.58],device='cuda')
    print(len(keys),len(val))
    best=np.inf
    start=monotonic()
    with (WEIGHTS/'motion.jsonl').open('w') as log:
        for i in range(STEPS):
            if i%len(keys)==0:rng.shuffle(keys)
            key=keys[i%len(keys)]
            first=rng.randrange(3)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=.00029*(1-.91*i/STEPS)
            total=loss(net,data[key].cuda(),first,7,rng.random()<.5)@weights
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rec=dict(step=i+1,scene=key,first=first,loss=total.item())
            if (i+1)%180==0:
                rec['val']=v=validate(net,val)
                print(i+1,v,round(monotonic()-start,1))
                if v['score']<best:
                    best=v['score']
                    save_file({k:p.contiguous() for k,p in net.state_dict().items()},WEIGHTS/'motion.safetensors',
                              metadata=dict(step=str(i+1),score=str(best)))
            log.write(json.dumps(rec,allow_nan=False)+'\n')
            if i%100==0:log.flush()
    print('complete')

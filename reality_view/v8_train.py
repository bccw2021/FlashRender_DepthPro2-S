"""Same training schedule, initialization and validation rule, with/without temporal loss."""
import torch
import random
import time
from safetensors.torch import save_file
from v8_net import *

STEPS=1152


def batch(r):
    key=r['id']
    x=np.load(ROOT/'data'/(key+'.x.npy'))
    with np.load(ROOT/'data'/(key+'.truth.npz')) as a:
        y=np.concatenate([a['target'],a['body'][...,None].astype('uint8')],-1)
    return torch.from_numpy(np.concatenate([x,y],-1)).cuda()


def mean(x,mask):
    return (x.abs().mean(1,True)*mask).sum()/mask.sum().clamp_min(1)


def loss(net,record,begin,n,flip=False):
    data=record[begin:begin+n]
    old=record[max(0,begin-1):max(0,begin-1)+1,...,:14]
    prev=torch.cat([old,data[:-1,...,:14]])
    if flip:data,prev=data.flip(2),prev.flip(2)
    x=view(data[...,:14])
    pred,w=net(x,view(prev))
    hole=x[:,6:7]
    body=hole*(data[...,17].unsqueeze(1)>0)
    err=pred-view(data[...,14:17])
    photo=mean(err,hole)
    car=mean(err,body)
    edge=mean(err.diff(dim=2),hole[:,:,1:])+mean(err.diff(dim=3),hole[:,:,:,1:])
    dt=mean(err.diff(dim=0),torch.maximum(hole[:-1],hole[1:]))
    return torch.stack([photo,car,dt,edge])


@torch.inference_mode()
def validate(net,val):
    measures=torch.stack([loss(net,q,0,len(q)) for q in val]).mean(0)*255
    a,b,c,d=measures.tolist()
    return dict(hole=a,body=b,dt=c,edge=d,score=a+.45*b+1.4*c)


def train(stage,trainset,val):
    torch.manual_seed(8008)
    rng=random.Random(815)
    net=network()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002,fused=True)
    weights=torch.tensor([1.,.65,1.65 if stage=='temporal' else 0.,.12],device='cuda')
    best=np.inf
    order=list(trainset)
    start=time.monotonic()
    with (WEIGHTS/(stage+'.jsonl')).open('w') as log:
        for i in range(STEPS):
            if i%len(order)==0:rng.shuffle(order)
            key=order[i%len(order)]
            begin=rng.randrange(5)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=.001*(1-.92*i/STEPS)
            errors=loss(net,trainset[key],begin,5,bool(rng.getrandbits(1)))
            value=(weights*errors).sum()
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            r=dict(step=i+1,scene=key,start=begin,loss=value.item())
            if (i+1)%192==0:
                net.eval()
                r['val']=v=validate(net,val)
                print(stage,i+1,v,round(time.monotonic()-start,2))
                if v['score']<best:
                    best=v['score']
                    save_file({k:t.contiguous() for k,t in net.state_dict().items()},WEIGHTS/(stage+'.safetensors'),
                              metadata=dict(stage=stage,step=str(i+1),score=str(best)))
                net.train()
            if i in (0,19,99):print(stage,i+1,value.item(),round(time.monotonic()-start,2))
            log.write(json.dumps(r,allow_nan=False)+'\n')
            if (i+1)%192==0:log.flush()


if __name__=='__main__':
    trainset={r['id']:batch(r) for r in dataset('train')}
    val=[batch(r) for r in dataset('val')]
    print('sequences',len(trainset),len(val))
    for stage in ('photo','temporal'):train(stage,trainset,val)
    print('complete')

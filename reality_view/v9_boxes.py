"""Dense 3D center votes and per-vehicle attributes, from two consecutive RGB-D inputs."""
import random
import time
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file,save_file
from v6_front import front
from v4_network import Motion,resize,pair
from v9_common import *
from v9_labels import simboxes


class Boxes(Motion):
    def __init__(self):
        super().__init__()
        self.head[1]=nn.Conv2d(16,11,1)
        self.register_buffer('dims9',torch.tensor([4.6,2.,1.7]).view(1,3,1,1),persistent=False)

    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.a(x.contiguous(memory_format=torch.channels_last))
            b=self.b(a)
            c=self.c(b)
            e=self.e(torch.cat([c,resize(self.d(c),c)],1))
            f=self.f(torch.cat([b,resize(e,b)],1))
            out=self.head(torch.cat([a,resize(f,a)],1)).float()
        z=(5/x[:,3:4].clamp_min(.08))*torch.exp(1.15*out[:,3:4].tanh())
        xy=x[:,11:13]*z+out[:,1:3].tanh()*3.5
        dims=self.dims9*torch.exp(.55*out[:,4:7].tanh())
        return torch.cat([out[:,:1],xy,z,dims,15*out[:,7:9].tanh(),out[:,9:11]],1)


def model(train=False):
    net=Boxes().cuda().to(memory_format=torch.channels_last)
    if train:
        state=front().state_dict()
        for key in ('head.1.weight','head.1.bias'):
            init=state[key]
            w=torch.zeros_like(net.state_dict()[key])
            w[0]=.5*(init[1]+init[2])-init[0]
            w[7:9]=init[3:5]
            state[key]=w
    else:state=load_file(WEIGHTS/'boxes.safetensors')
    net.load_state_dict(state)
    return net.train(train).requires_grad_(train)


def features(rgb,z,p,k,prev=None):
    x=torch.as_tensor(rgb,device='cuda').permute(0,3,1,2).float()/255
    d=torch.as_tensor(z,device='cuda',dtype=torch.float32).clamp(.5,180.)
    pose=torch.as_tensor(p,device='cuda',dtype=torch.float32)
    return pair(x,d,pose,k,prev)


def pack(x,ids,boxes):
    lookup=np.zeros((int(ids.max())+1,12),'float32')
    for row in boxes:
        if row[0]<len(lookup):lookup[int(row[0])]=row
    y=lookup[ids]
    y[...,0]=ids>0
    return torch.cat([x,torch.from_numpy(y).cuda().permute(2,0,1)],0).half()


def store(sets):
    rig=rigs()['av2']
    real={}
    for r in load('labels')['rows']:
        if r['split'] not in sets:continue
        c,i=r['c'],r['i']
        z=rig.get(c,i)
        a=rig.get(c,i-1)
        x,_=features(np.stack([a[0],z[0]]),np.stack([a[1],z[1]]),np.stack([a[3],z[3]]),z[2])
        with np.load(ROOT/'labels'/(r['key']+'.npz')) as lab:
            real[r['key']]=pack(x[-1],lab['ids'],lab['boxes'])
    sim={}
    for r in jobs(*sets):
        d=torch.load(V6/'data'/(r['id']+'.pt'),mmap=True,weights_only=True)
        x,_=features(d['src'],d['z'],d['src_pose'],r['K'])
        for i in [2,5,8]:
            ids=d['instances'][i,1::2,1::2].numpy()
            sim[r['id']+'_'+str(i)]=pack(x[i],ids,simboxes(r,i))
    print(sets,len(sim),len(real))
    return real,sim


def objective(net,batch):
    t=batch.float()
    y=t[:,13:]
    p=net(t[:,:13])
    fg=y[:,0]
    prob=p[:,0].sigmoid()
    cls=F.binary_cross_entropy_with_logits(p[:,0],fg,pos_weight=p.new_tensor(2.))
    dice=1-2*(prob*fg).sum()/((prob+fg).sum()+1)
    def reduce(a,m=fg):
        return (a.abs().mean(1)*m).sum()/m.sum().clamp_min(1)
    pos=reduce((p[:,1:4]-y[:,1:4])/(1+.12*y[:,3:4]))
    size=reduce(p[:,4:7]-y[:,4:7])
    vel=reduce(p[:,7:9]-y[:,7:9],fg*y[:,11])
    heading=reduce(p[:,9:11]-y[:,9:11])
    return torch.stack([cls+dice,pos,size,vel,heading])


@torch.inference_mode()
def validate(net,pools):
    net.eval()
    res=[]
    for data in pools:
        entries=list(data.values())
        res.append(torch.stack([objective(net,torch.stack(entries[j:j+6])) for j in range(0,len(entries),6)]).mean(0))
    v=torch.stack(res)
    net.train()
    return dict(real=v[0].tolist(),sim=v[1].tolist(),score=float(v.mean(0)@weights))


if __name__=='__main__':
    torch.manual_seed(910)
    rng=random.Random(911)
    net=model(True)
    weights=torch.tensor([1.,.45,.32,.095,.28],device='cuda')
    pools=store(['train'])
    val=store(['val'])
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.002,fused=True)
    best=np.inf
    start=time.monotonic()
    with (WEIGHTS/'boxes.jsonl').open('w') as log:
        for step in range(1,1537):
            keys=[rng.sample(list(p),3) for p in pools]
            batch=torch.stack([p[k] for p,b in zip(pools,keys) for k in b])
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=.0005*(1-.9*step/1536)
            loss=objective(net,batch)@weights
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rec=dict(step=step,keys=keys,loss=loss.item())
            if step%192==0:
                v=validate(net,val)
                rec['validation']=v
                print('validation',step,v)
                if v['score']<best:
                    best=v['score']
                    save_file({k:t.contiguous() for k,t in net.state_dict().items()},WEIGHTS/'boxes.safetensors',
                              metadata=dict(step=str(step),score=str(best)))
            log.write(json.dumps(rec,allow_nan=False)+'\n')
            if step in (1,10) or step%100==0:
                print(step,loss.item(),round(time.monotonic()-start,2))
                log.flush()
    print('complete')

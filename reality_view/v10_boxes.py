"""Dense 3D center votes and per-vehicle attributes, from two consecutive RGB-D inputs."""
import random
import time
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file,save_file
from v6_front import front
from v4_network import Motion,resize,pair
from v10_common import *
from v9_labels import simboxes


class Instances(Motion):
    def __init__(self):
        super().__init__()
        self.head[1]=nn.Conv2d(16,12,1)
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
        return torch.cat([out[:,:1],xy,z,dims,15*out[:,7:9].tanh(),out[:,9:12]],1)


def model(train=False,name='instances'):
    net=Instances()
    if train:
        state=load_file(V9/'weights/boxes.safetensors')
        for k in ('head.1.weight','head.1.bias'):
            state[k]=torch.cat([state[k],torch.zeros_like(state[k][:1])],0)
        state['head.1.bias'][-1]=-3.
    else:state=load_file(WEIGHTS/(name+'.safetensors'))
    net.load_state_dict(state)
    return net.to('cuda',memory_format=torch.channels_last).train(train).requires_grad_(train)


def encode_labels(ids,boxes):
    ids=ids.astype(np.int32)
    lookup=np.zeros((int(ids.max())+1,12),'float32')
    for row in boxes:
        if row[0]<len(lookup):lookup[int(row[0])]=row
    y=lookup[ids]
    counts=np.bincount(ids.ravel())
    y[...,0]=ids>0
    weights=np.where(ids>0,np.clip(18/np.sqrt(counts[ids]),.65,3.5),1.)
    # Supervise inside edges including contact between two different vehicles.
    edge=np.zeros_like(ids,bool)
    for axis in range(2):
        a,b=(slice(1,None),slice(None)) if axis==0 else (slice(None),slice(1,None))
        changed=np.diff(ids,axis=axis)!=0
        edge[a,b]|=changed
        if axis==0:edge[:-1,:]|=changed
        else:edge[:,:-1]|=changed
    target=np.concatenate([y,weights[...,None],(edge&(ids>0))[...,None]],-1)
    return torch.as_tensor(target,dtype=torch.float16,device='cuda').permute(2,0,1)


def real_input(r,rig):
    from v9_boxes import features
    c,i=r['c'],r['i']
    seq=[rig.get(c,j) for j in (i-1,i)]
    x,_=features(*(np.stack([v[k] for v in seq]) for k in (0,1,3)),rig.k[c])
    return x[-1]


def store():
    from v9_boxes import features
    cams=cameras()
    pools={k:{} for k in ('train','legacy_train','legacy_val','dev','sim','simval')}
    for r in load('labels')['rows']:
        if r["group"] not in pools:continue
        x=real_input(r,cams[r['rig']])
        pools[r['group']][r['key']]=torch.cat([x.half(),encode_labels(*targets(r))])
    for r in jobs('train','val'):
        d=torch.load(V6/'data'/(r['id']+'.pt'),weights_only=True,mmap=True)
        x,_=features(d['src'],d['z'],d['src_pose'],r['K'])
        for i in (2,5,8):
            y=encode_labels(d['instances'][i,1::2,1::2].numpy(),simboxes(r,i))
            pools['sim' if r['split']=='train' else 'simval'][r['id']+'_'+str(i)]=torch.cat([x[i].half(),y])
    print({k:len(v) for k,v in pools.items()})
    return pools


def objective(net,data,augment=False):
    x,y=data[:,:13].float(),data[:,13:].float()
    if augment:
        if rng.random()<.5:
            x,y=x.flip(3),y.flip(3)
            x[:,11].neg_()
            for k in (1,7,9):y[:,k].neg_()
        gain=rng.uniform(.78,1.19)
        for k in (0,4):x[:,k:k+3].mul_(gain).clamp_(0,1)
        x[:,8:11]=(x[:,:3]-x[:,4:7])*2
    p=net(x)
    fg=y[:,0]
    w=fg*y[:,12]
    prob=p[:,0].sigmoid()
    weights=torch.where(fg>0,2.4*y[:,12],1.)
    ce=F.binary_cross_entropy_with_logits(p[:,0],fg,weight=weights)
    dice=1-2*(prob*fg).sum()/((prob+fg).sum()+1)
    edge=F.binary_cross_entropy_with_logits(p[:,11],y[:,13],pos_weight=p.new_tensor(10.))
    def reduce(v,weight=w):
        return (v.abs().mean(1)*weight).sum()/(weight.sum()+1)
    loc=reduce((p[:,1:4]-y[:,1:4])/(1+.10*y[:,3:4]))
    dims=reduce(p[:,4:7]-y[:,4:7])
    speed=(y[:,7:9]**2).sum(1)
    vel=reduce(p[:,7:9]-y[:,7:9],w*y[:,11]*(1+2*(speed>1)))
    yaw=reduce(p[:,9:11]-y[:,9:11])
    return torch.stack([ce+dice,loc,dims,vel,yaw,edge])


@torch.inference_mode()
def validate(net,pools):
    net.eval()
    result={}
    for k in ['legacy_val','dev','simval']:
        items=list(pools[k].values())
        stats=torch.stack([objective(net,torch.stack(items[i:i+8])) for i in range(0,len(items),8)]).mean(0)
        result[k]=stats.tolist()
    result['score']=float(np.average(list(result.values()),axis=0,weights=[.32,.48,.2])@coef)
    net.train()
    return result


def train(pools,extra):
    global rng
    torch.manual_seed(1001)
    rng=random.Random(1002)
    net=model(True)
    opt=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.002,fused=True)
    w=torch.tensor(coef,device='cuda',dtype=torch.float32)
    choices={k:list(v) for k,v in pools.items()}
    name='instances' if extra else 'legacy'
    start=time.monotonic()
    best=np.inf
    with (WEIGHTS/(name+'.jsonl')).open('w') as log:
        for step in range(1,STEPS+1):
            batch=[]
            picked=[]
            for k,n in [('legacy_train',3),('train' if extra else 'legacy_train',3),('sim',2)]:
                keys=rng.sample(choices[k],n)
                batch.extend(pools[k][key] for key in keys)
                picked.extend(keys)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=.00032*(1-.91*step/STEPS)
            total=objective(net,torch.stack(batch),True)@w
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rec=dict(step=step,loss=total.item(),keys=picked)
            if step%240==0:
                rec['val']=v=validate(net,pools)
                print(name,step,round(time.monotonic()-start,1),v['score'])
                if v['score']<best:
                    best=v['score']
                    save_file({k:t.contiguous() for k,t in net.state_dict().items()},WEIGHTS/(name+'.safetensors'),
                              metadata={'step':str(step),'score':str(best)})
            log.write(json.dumps(rec,allow_nan=False)+'\n')
    print(name,'best',best)


STEPS=2160
coef=[1.,.64,.25,.145,.3,.48]
if __name__=='__main__':
    pools=store()
    train(pools,True)
    train(pools,False)
    print('complete')

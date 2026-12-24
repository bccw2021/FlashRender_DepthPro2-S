"""Refine the frozen V10 fusion output using local RGB detail and occlusion support."""
import random
from time import monotonic
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from v7_net import block,resize
from v8_train import mean
from v9_net import view,concat_features,source
from v10_train import network as frozen
from v11_common import *

STEPS=1728


class Details(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=block(44,24,2)
        self.context=nn.Sequential(block(24,32,2),block(32,32))
        self.head=nn.Sequential(block(56,24),nn.Conv2d(24,12,1),nn.PixelShuffle(2))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.down(x.contiguous(memory_format=torch.channels_last))
            b=resize(self.context(a),a)
            return self.head(torch.cat([a,b],1)).float()


class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=frozen()
        self.refine=Details()

    def forward(self,x,prev):
        y=self.base(x,prev)
        # No temporal feedback from synthesized RGB. Explicitly preserve locked pixels.
        active=(x[:,6:7]>0)&((x[:,7:8]>0)|(x[:,11:12]>0))
        edge=y-F.avg_pool2d(y,5,1,2,count_include_pad=False)
        feat=torch.cat([x,prev,y,edge,y-x[:,:3],(y-x[:,8:11])*(x[:,11:12]>0)],1)
        correction=.22*self.refine(feat).tanh()
        return torch.where(active,(y+correction).clamp(0,1),y)


def network(train=False):
    net=Refine()
    if not train:net.refine.load_state_dict(load_file(WEIGHTS/'detail.safetensors'))
    net.to('cuda',memory_format=torch.channels_last).eval()
    net.refine.train(train).requires_grad_(train)
    return net


def pack(r):
    key=r['id']
    with np.load(ROOT/'data'/(key+'.npz')) as a:x=concat_features(source(key),a['full'])
    with np.load(V8/'data'/(key+'.truth.npz')) as a:
        body=a['body']
        left=np.zeros_like(body)
        for j in (1,2,3):left[j:]|=body[:-j]&~body[j:]
        y=np.concatenate([a['target'],body[...,None],left[...,None]],-1)
    return torch.from_numpy(np.concatenate([x,y],-1))


def loss(net,q,start,n,flip=False):
    q=q.cuda()
    d=q[start:start+n]
    prev=torch.cat([q[max(0,start-1):max(0,start-1)+1,...,:16],d[:-1,...,:16]])
    if flip:d,prev=d.flip(2),prev.flip(2)
    x=view(d[...,:16])
    y=net(x,view(prev))
    hole=x[:,6:7]
    car=d[...,19].unsqueeze(1).float()
    vac=hole*d[...,20].unsqueeze(1)
    rim=hole*(F.max_pool2d(car,7,1,3)+F.max_pool2d(-car,7,1,3))
    err=y-view(d[...,16:19])
    grad=mean(err.diff(dim=2),rim[:,:,1:])+mean(err.diff(dim=3),rim[:,:,:,1:])
    dt=mean(err.diff(dim=0),torch.maximum(hole[1:],hole[:-1]))
    dd=mean(err.diff(n=2,dim=0),torch.maximum(hole[1:-1],torch.maximum(hole[2:],hole[:-2])))
    return torch.stack([mean(err,hole),mean(err,car*hole),mean(err,rim),mean(err,vac),grad,dt,dd])


@torch.inference_mode()
def validate(net,val):
    net.refine.eval()
    x=torch.stack([loss(net,q,0,len(q)) for q in val]).mean(0)*255
    net.refine.train()
    d=dict(zip(['hole','body','rim','vacated','grad','dt','dd'],x.tolist()))
    d['score']=float(x@weights)
    return d


if __name__=='__main__':
    torch.manual_seed(1110)
    rng=random.Random(1111)
    data={r['id']:pack(r) for r in jobs('train')}
    val=[pack(r) for r in jobs('val')]
    keys=list(data)
    net=network(True)
    opt=torch.optim.AdamW(net.refine.parameters(),lr=.00065,weight_decay=.002,fused=True)
    weights=torch.tensor([1.,1.3,.85,.60,.28,3.25,.42],device='cuda')
    best=float('inf')
    t=monotonic()
    print('initial',validate(net,val))
    with (WEIGHTS/'detail.jsonl').open('w') as log:
        for i in range(STEPS):
            if i%len(keys)==0:rng.shuffle(keys)
            key=keys[i%len(keys)]
            first=rng.randrange(3)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=.00065*(1-.94*i/STEPS)
            total=loss(net,data[key],first,7,rng.random()<.5)@weights
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.refine.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rec=dict(step=i+1,scene=key,first=first,loss=total.item())
            if (i+1)%216==0:
                rec['val']=v=validate(net,val)
                print(i+1,v,round(monotonic()-t,1))
                if v['score']<best:
                    best=v['score']
                    save_file({k:p.contiguous() for k,p in net.refine.state_dict().items()},WEIGHTS/'detail.safetensors',
                              metadata=dict(step=str(i+1),score=str(best)))
            log.write(json.dumps(rec,allow_nan=False)+'\n')
    print('complete')

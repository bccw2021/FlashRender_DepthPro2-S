"""Dense 3D center votes and per-vehicle attributes, from two consecutive RGB-D inputs."""
import random
import time
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file,save_file
from v6_front import front
from v4_network import Motion,resize,pair
from v11_common import *
from v9_labels import simboxes


class Instances(Motion):
    def __init__(self):
        super().__init__()
        self.head[1]=nn.Conv2d(16,16,1)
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
        return torch.cat([out[:,:1],xy,z,dims,15*out[:,7:9].tanh(),out[:,9:]],1)



from v10_boxes import encode_labels,real_input
from v9_boxes import features
from collections import defaultdict

STEPS=2400


def model(train=False):
    net=Instances()
    if train:
        state=load_file(V10/'weights/instances.safetensors')
        for k in ('head.1.weight','head.1.bias'):
            state[k]=torch.cat([state[k],torch.zeros_like(state[k][:4])],0)
    else:state=load_file(WEIGHTS/'votes.safetensors')
    net.load_state_dict(state)
    return net.to('cuda',memory_format=torch.channels_last).train(train).requires_grad_(train)


def pack(x,ids,boxes):
    # Offset to visible mask centroid and scale are an instance-specific embedding.
    enc=np.zeros((*ids.shape,4),'float32')
    samples={}
    for key in np.unique(ids):
        if key==0:continue
        y,u=np.where(ids==key)
        w,h=np.ptp(u)+1,np.ptp(y)+1
        enc[y,u]=np.stack([(u.mean()-u)/w,(y.mean()-y)/h,
                           np.full(len(y),np.log(w/24)),np.full(len(y),np.log(h/18))],1)
        sel=np.linspace(0,len(y)-1,24).round().astype(int)
        samples[int(key)]=(y*208+u)[sel]
    return torch.cat([x.half(),encode_labels(ids,boxes),torch.from_numpy(enc).cuda().permute(2,0,1).half()]).cpu(),samples


def dataset():
    cams=previous()
    pools=defaultdict(dict)
    history=defaultdict(list)
    samples={}
    for r in load10('labels')['rows']:
        k=r['group']
        if k not in ('legacy_train','train','dev','legacy_val'):continue
        rig=cams[r['rig']]
        uid=r['key']
        pools[k][uid],samples[uid]=pack(real_input(r,rig),*targets(r))
        history[k,r['rig'],r['c']].append((r['n'],uid,rig.poses[r['c']][r['i'],:3,:3]))
    triplets=defaultdict(list)
    for (group,_,_),seq in history.items():
        seq.sort(key=lambda t:t[0])
        for i in range(2,len(seq)):
            tri=seq[i-2:i+1]
            if tri[-1][0]-tri[0][0]!=2:continue
            keys=[a[1] for a in tri]
            common=sorted(set.intersection(*(set(samples[k]) for k in keys)))[:20]
            idx=np.zeros((3,20,24),np.int64)
            for j,k in enumerate(keys):
                for l,c in enumerate(common):idx[j,l]=samples[k][c]
            triplets[group].append((keys,idx,np.stack([a[2] for a in tri]),np.arange(20)<len(common)))
    for r in jobs('train','val'):
        d=torch.load(V6/'data'/(r['id']+'.pt'),weights_only=True,mmap=True)
        x,_=features(d['src'],d['z'],d['src_pose'],r['K'])
        for i in (2,5,8):
            ids=d['instances'][i,1::2,1::2].numpy()
            pools['sim' if r['split']=='train' else 'simval'][r['id']+'_'+str(i)]=pack(x[i],ids,simboxes(r,i))[0]
    print('triplets',{k:(len(v),int(sum(t[-1].sum() for t in v))) for k,v in triplets.items()})
    return pools,triplets


def temporal(p,y,triplets,flip):
    # Align the predicted minus labelled center, velocity and heading residuals to world axes.
    idx=torch.as_tensor(np.concatenate([t[1] for t in triplets]),device='cuda')
    rot=torch.as_tensor(np.concatenate([t[2] for t in triplets]),device='cuda',dtype=torch.float32)
    valid=torch.as_tensor(np.stack([t[3] for t in triplets]),device='cuda')
    err=p[:6,:11]-y[:6,:11]
    if flip:
        err=err.flip(3)*p.new_tensor([1,-1,1,1,1,1,1,-1,1,-1,1])[None,:,None,None]
    v=err.flatten(2).gather(2,idx.flatten(1)[:,None].expand(-1,11,-1)).view(6,11,20,24).mean(-1)
    zero=torch.zeros_like(v[:,1])
    delta=torch.stack([v[:,1:4],torch.stack([v[:,7],zero,v[:,8]],1),
                       torch.stack([v[:,9],zero,v[:,10]],1)],1)
    world=(rot[:,None]@delta).view(2,3,3,3,20)
    change=(world[:,1:]-world[:,:-1]).abs().mean((1,3))
    return ((change*p.new_tensor([.28,.11,.6])[None,:,None]).sum(1)*valid).sum()/valid.sum().clamp_min(1)


def objective(net,batch,tri=None):
    x,y=batch[:,:13].float(),batch[:,13:].float()
    flip=tri is not None and rng.random()<.5
    if flip:
        x,y=x.flip(3),y.flip(3)
        x[:,11].neg_()
        for j in (1,7,9,14):y[:,j].neg_()
    if tri:
        gain=rng.uniform(.77,1.22)
        for j in (0,4):x[:,j:j+3].mul_(gain).clamp_(0,1)
        x[:,8:11]=(x[:,:3]-x[:,4:7])*2
    p=net(x)
    fg=y[:,0]
    w=fg*y[:,12]
    prob=p[:,0].sigmoid()
    bce=F.binary_cross_entropy_with_logits(p[:,0],fg,weight=torch.where(fg>0,2.7*y[:,12],1.))
    dice=1-2*(prob*fg).sum()/((prob+fg).sum()+1)
    edge=F.binary_cross_entropy_with_logits(p[:,11],y[:,13],pos_weight=p.new_tensor(10.))
    def mean(a,m=w):return (a.abs().mean(1)*m).sum()/(1+m.sum())
    loc=mean((p[:,1:4]-y[:,1:4])/(1+.10*y[:,3:4]))
    dims=mean(p[:,4:7]-y[:,4:7])
    moving=y[:,7:9].square().sum(1)>1
    vel=mean(p[:,7:9]-y[:,7:9],w*y[:,11]*(1+1.75*moving))
    angle=mean(p[:,9:11]-y[:,9:11],w*(1+moving.float()))
    votes=mean(p[:,12:14]-y[:,14:16])
    extent=mean(p[:,14:16]-y[:,16:18])
    cons=temporal(p,y,tri,flip) if tri else p.new_zeros(())
    return torch.stack([bce+dice,loc,dims,vel,angle,edge,votes,extent,cons])


@torch.inference_mode()
def validate(net):
    net.eval()
    result={}
    for k in ('legacy_val','dev','simval'):
        rows=list(data[k].values())
        stats=torch.stack([objective(net,torch.stack(rows[i:i+8]).cuda()) for i in range(0,len(rows),8)]).mean(0)
        result[k]=stats.tolist()
    result['score']=float(np.average(list(result.values()),axis=0,weights=[.35,.45,.2])@coef)
    net.train()
    return result


if __name__=='__main__':
    torch.manual_seed(1101)
    rng=random.Random(1102)
    net=model(True)
    data,tri=dataset()
    coef=[1.,.48,.18,.13,.36,.3,2.6,.65,.48]
    weights=torch.tensor(coef,device='cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=.00036,weight_decay=.002,fused=True)
    sim=list(data['sim'])
    start=time.monotonic()
    best=np.inf
    with (WEIGHTS/'votes.jsonl').open('w') as log:
        for step in range(1,STEPS+1):
            take=[rng.choice(tri[k]) for k in ('legacy_train','train')]
            pair=rng.sample(sim,2)
            frames=[data[group][key] for group,t in zip(('legacy_train','train'),take) for key in t[0]]
            batch=torch.stack(frames+[data['sim'][key] for key in pair]).cuda()
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=.00036*(1-.92*step/STEPS)
            parts=objective(net,batch,take)
            loss=parts@weights
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rec=dict(step=step,loss=loss.item(),keys=take[0][0]+take[1][0]+pair,consistency=parts[-1].item())
            if step%240==0:
                rec['val']=v=validate(net)
                print('step',step,round(time.monotonic()-start,1),v['score'],v['dev'][6:8])
                if v['score']<best:
                    best=v['score']
                    save_file({k:t.contiguous() for k,t in net.state_dict().items()},WEIGHTS/'votes.safetensors',
                              metadata={'step':str(step),'score':str(best)})
            log.write(json.dumps(rec,allow_nan=False)+'\n')
    print('complete',best)

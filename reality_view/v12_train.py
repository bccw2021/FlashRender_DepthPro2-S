"""Train multilevel target conditioning through all four FlashRender updates."""
import random
import time
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file,save_file
from mid_model import load_model,conditions,rollout,loss_fn,records
from reality_view.adapter import project_to_target,temporal_groups
from v12_vision import MID,WEIGHTS,sha,save,vision

V1=MID/'mid_v1/geometry_adapter.safetensors'


class SpatialBridge(nn.Module):
    indices=(5,15,25)

    def __init__(self):
        super().__init__()
        self.reduce=nn.Sequential(nn.Linear(1536,96),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(194,128),nn.SiLU(),nn.LayerNorm(128))
        self.heads=nn.ModuleList(nn.Linear(128,1536,bias=False) for _ in self.indices)
        for head in self.heads:
            nn.init.zeros_(head.weight)

    def forward(self,taps,uv,z):
        b,t,h,w,_=taps[0].shape
        if len(taps)!=4 or z.shape!=(b,t,h*16,w*16) or uv.shape!=(*z.shape,2):
            raise ValueError("Expected pixel UV and depth aligned to patch grid")
        src=self.reduce(torch.cat([F.layer_norm(a.float(),(384,)) for a in taps],-1))
        aligned=project_to_target(src.reshape(b*t,h,w,-1).permute(0,3,1,2),uv,z)
        feat=self.fuse(temporal_groups(torch.cat((aligned,src),-1))).flatten(1,3)
        return {i:.35*head(feat).tanh() for i,head in zip(self.indices,self.heads)}


def load_frozen(decoder=False):
    pipe=load_model(decoder=decoder)
    pipe.dit.geometry_adapter.load_state_dict(load_file(V1))
    pipe.dit.requires_grad_(False).eval()
    assert pipe.dit.require_clip_embedding and len(pipe.dit.blocks)==30
    assert pipe.image_encoder is None and pipe.text_encoder is None
    return pipe,vision()


def trained():
    net=SpatialBridge()
    net.load_state_dict(load_file(WEIGHTS/'blocks.safetensors'))
    return net.cuda().eval().requires_grad_(False)


def train():
    torch.manual_seed(1202)
    rng=random.Random(1202)
    data=records()
    pool=[]
    for d,n in [('sim',40),('road',16)]:
        pool.extend(rng.sample([r for r in data if r['domain']==d and r['split']=='train'],n))
    rng.shuffle(pool)
    probe=[r for r in data if r['id'] in ('road_00','road_01','sim_010','sim_011')]
    assert len(probe)==4 and all(r['split']=='val' for r in probe)
    pipe,img=load_frozen()
    net=SpatialBridge().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.01)
    result=dict(indices=net.indices,train=[r['id'] for r in pool],val=[r['id'] for r in probe],
                vision=sha(WEIGHTS/'vision.safetensors'),geo=sha(V1),manifest=sha(MID/'pairs.json'),
                frozen=sum(p.numel() for p in pipe.dit.parameters()),params=sum(p.numel() for p in net.parameters()),
                steps=[],trace=[])
    print("Frozen including V1",result['frozen'],"trainable",result['params'])

    def sample(r):
        c,g,goal,w=conditions(pipe,r)
        c['clip_feature']=img(g[0]).bfloat16()
        return c,g,pipe.dit.geometry_adapter(*g),goal,w

    @torch.no_grad()
    def validate(k):
        scores={}
        for i,r in enumerate(probe):
            c,g,res,goal,w=sample(r)
            blocks=net(*g)
            z=rollout(pipe,dict(c,uve_blocks=blocks),res,0)
            if k==i==0:
                plain=rollout(pipe,c,res,0)
                assert all(a.count_nonzero()==0 for a in blocks.values()) and torch.equal(z,plain)
                result['zero_max_abs']=float((z-plain).abs().max())
            scores[r['id']]=float(loss_fn(z,goal,w))
        row=dict(step=k,mean=sum(scores.values())/len(scores),scores=scores)
        print('val',row)
        result['trace'].append(row)
        if k and ('best' not in result or row['mean']<result['best']['mean']):
            result['best']=row
            save_file(net.state_dict(),WEIGHTS/'blocks.safetensors',metadata=dict(step=str(k)))
            result['sha256']=sha(WEIGHTS/'blocks.safetensors')
        save('train',result)

    validate(0)
    for k,r in enumerate(pool,1):
        start=time.monotonic()
        c,g,res,goal,w=sample(r)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.0006*(1-.8*(k-1)/len(pool))
        a=net(*g)
        z=rollout(pipe,dict(c,uve_blocks=a),res,120200+k)
        mse=loss_fn(z,goal,w)
        mag=torch.stack([x.square().mean() for x in a.values()])
        loss=mse*(.5 if r['domain']=='road' else 1.)+.001*mag.mean()
        loss.backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if k==1:
            assert all(h.weight.grad.norm()>0 for h in net.heads)
            assert all(p.grad is None for p in pipe.dit.parameters())
        if k==2: assert net.reduce[0].weight.grad.norm()>0
        opt.step()
        row=dict(step=k,id=r['id'],mse=mse.item(),rms=mag.detach().sqrt().tolist(),grad=grad.item(),
                 seconds=round(time.monotonic()-start,3),GiB=round(torch.cuda.max_memory_allocated()/2**30,2))
        result['steps'].append(row)
        print(row)
        del z,c,g,res,goal,w,a,loss,mse,mag
        if k%14==0:validate(k)
    print("complete",result['best'])


if __name__=='__main__':train()

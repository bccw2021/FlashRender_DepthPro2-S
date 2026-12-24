"""Predict the 257 Wan image-context tokens from DepthPro2-S features alone."""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
from safetensors.torch import load_file,save_file

ROOT=Path(__file__).resolve().parents[1]/'results'
MID=ROOT/'mid'
OUT=ROOT/'fusion_v12'
WEIGHTS=OUT/'weights'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return torch.load(path,weights_only=True,map_location='cpu',mmap=True)


def save(key,x):
    p=OUT/(key+'.json')
    p.with_suffix('.partial').write_text(json.dumps(x,allow_nan=False,indent=2))
    p.with_suffix('.partial').replace(p)


def dataset():
    rows=json.loads((MID/'pairs.json').read_text())
    assert len({r['group'] for r in rows})==len(rows)==len({r['source_sha256'] for r in rows})
    return rows


class ImageTokens(nn.Module):
    """The class and patch means are frozen train-split biases, never test images."""
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(1536,256),nn.SiLU(),nn.LayerNorm(256))
        self.context=nn.Sequential(nn.Linear(256,192),nn.SiLU(),nn.Linear(192,256))
        self.patch=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,1280))
        self.cls=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,1280))
        self.register_buffer('prior',torch.zeros(1,257,1280))
        for m in (self.patch[-1],self.cls[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    @staticmethod
    def features(taps):
        # Four B,T,H/16,W/16,384 tensors from the same encoder call as depth.
        if len(taps)!=4:raise ValueError('Expected four DepthPro2-S taps')
        patches=[]
        for x in taps:
            x=F.layer_norm(x[:,0].float(),(384,))
            y=F.interpolate(x.permute(0,3,1,2),(16,16),mode='bilinear',align_corners=False,antialias=True)
            patches.append(y.flatten(2).transpose(1,2))
        return torch.cat(patches,-1)

    def predict(self,x):
        a=self.project(x)
        b=self.context(a.mean(1,keepdim=True))
        return self.prior+torch.cat((self.cls(b),self.patch(a+b)),1)

    def forward(self,taps):
        return self.predict(self.features(taps))


def vision():
    net=ImageTokens()
    net.load_state_dict(load_file(WEIGHTS/'vision.safetensors'))
    return net.cuda().eval().requires_grad_(False)


def paired(rows):
    features,labels=[],[]
    for r in rows:
        assert r['split'] in ('train','val')
        data=read(MID/'pairs'/(r['id']+'.pt'))
        c=read(MID/'cached'/(r['id']+'.pt'))
        assert data['meta']==c['meta']==r
        x=data['taps'][:,:1].cuda().unsqueeze(1).unbind(0)
        features.append(ImageTokens.features(x))
        # Wan's frozen img_emb starts with LayerNorm. Distill in that space.
        labels.append(F.layer_norm(c['clip_feature'].cuda().float(),(1280,)))
    return torch.cat(features),torch.cat(labels)


def train():
    torch.manual_seed(1201)
    train,val=[[r for r in dataset() if r['split']==split] for split in ('train','val')]
    assert (len(train),len(val))==(112,14)
    x,y=paired(train)
    xv,yv=paired(val)
    net=ImageTokens().cuda()
    net.prior.copy_(y.mean(0,keepdim=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02,fused=True)
    steps=840
    best=float('inf')
    trace=[]
    def measure(a,b):
        c=F.cosine_similarity(a,b,-1)
        return dict(mse=float((a-b).square().mean()),cosine=float(c.mean()),cls=float(c[:,0].mean()))
    def score(i):
        nonlocal best
        with torch.no_grad():
            pred=net.predict(xv)
            stats=measure(pred,yv)
            per={d:measure(pred[[r['domain']==d for r in val]],yv[[r['domain']==d for r in val]]) for d in ('road','sim')}
            trace.append(dict(step=i,**stats,domains=per))
            if stats['mse']<best:
                best=stats['mse']
                save_file(net.state_dict(),WEIGHTS/'vision.safetensors',metadata=dict(step=str(i)))
        print(i,stats)
    score(0)
    for step in range(1,steps+1):
        opt.zero_grad(set_to_none=True)
        ix=torch.randint(len(x),(12,),device='cuda')
        pred=net.predict(x[ix])
        loss=(pred-y[ix]).square().mean()+.12*(pred[:,0]-y[ix,0]).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.param_groups[0]['lr']=.001*(1-.95*step/steps)
        opt.step()
        if step%70==0:score(step)
    bestrow=min(trace,key=lambda r:r['mse'])
    assert bestrow['step']>0
    save('vision',dict(train=[r['id'] for r in train],val=[r['id'] for r in val],steps=steps,
                       params=sum(p.numel() for p in net.parameters()),trace=trace,best=bestrow,
                       sha256=sha(WEIGHTS/'vision.safetensors')))
    print('complete',bestrow)


if __name__=='__main__':train()

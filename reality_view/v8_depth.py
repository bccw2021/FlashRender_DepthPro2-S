"""Sparse metric supervision for a bounded residual on frozen DepthPro2-S depth."""
import torch
from torch import nn
from safetensors.torch import save_file,load_file
from v8_common import *


def features(z,u,v,fx,fy,cx,cy):
    x=(u+.5-cx)/fx
    y=(v+.5-cy)/fy
    return torch.stack([(z.log()-2.5)*.7,4/z,2*x.abs(),3*y,(y*z/2).clamp(-2,2),
                        (fx-350)/150, (z/50).clamp(max=2)],-1)


class Align(nn.Module):
    def __init__(self):
        super().__init__()
        self.regressor=nn.Sequential(nn.Linear(7,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.regressor[-1].weight)
        nn.init.zeros_(self.regressor[-1].bias)
    def forward(self,f):
        return .39*torch.tanh(self.regressor(f).squeeze(-1))

    @torch.inference_mode()
    def correct(self,z,k):
        # No LiDAR or supervision is required when rendering.
        t=torch.as_tensor(z,dtype=torch.float32,device='cuda').clamp(.5,180)
        K=torch.as_tensor(k,dtype=torch.float32,device='cuda').view(-1,1,1,4)
        u=torch.arange(W,device='cuda')[None,None,:]
        v=torch.arange(H,device='cuda')[None,:,None]
        f=features(t,u.expand_as(t),v.expand_as(t),*(p.expand_as(t) for p in K.unbind(-1)))
        return (t*self(f).exp()).clamp(.5,180.).cpu().numpy()


def model():
    net=Align().cuda()
    net.load_state_dict(load_file(WEIGHTS/'align.safetensors'))
    return net.eval().requires_grad_(False)


def samples(rows,rig):
    arrays=[]
    for r in rows:
        c,i=r['c'],r['i']
        with np.load(ROOT/'lidar'/('%03d.npz'%r['n'])) as a:
            ix=a[f'ix{c}']
            gt=a[f'z{c}']
        z=rig.get(c,i)[1].ravel()[ix]
        col=[z,gt,ix%W,ix//W,c,*rig.k[c]]
        arrays.append(np.column_stack(np.broadcast_arrays(*col)).astype('float32'))
    arr=torch.from_numpy(np.concatenate(arrays)).cuda()
    z,gt,u,v,cam,*k=arr.T
    return features(z,u,v,*k),z,gt,cam


@torch.no_grad()
def predict(net,f,z):
    return torch.cat([net(x) for x in f.split(262144)]).exp()*z


def metrics(p,gt):
    diff=(p-gt).abs()
    return dict(n=len(gt),absrel=float((diff/gt).mean()),mae=float(diff.mean()),
                rmse=float(diff.square().mean().sqrt()),delta=float((torch.maximum(p/gt,gt/p)<1.25).float().mean()))


def main():
    rig=rigs()['av2']
    rows=load('lidar')
    select=lambda k:[r for r in rows if r['split']==k]
    f,z,gt,_=samples(select('train'),rig)
    vf,vz,vg,_=samples(select('val'),rig)
    scale=(gt/z).median()
    torch.manual_seed(8055)
    net=Align().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01,fused=True)
    best=np.inf
    for i in range(1,1201):
        idx=torch.randint(len(gt),(16384,),device='cuda')
        shift=net(f[idx])
        err=(z[idx].log()+shift-gt[idx].log())
        loss=(err.square()+.025**2).sqrt().mean()+.065*shift.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i%100==0:
            val=metrics(predict(net,vf,vz),vg)
            print(i,loss.item(),val)
            if val['absrel']<best:
                best=val['absrel']
                step=i
                save_file(net.state_dict(),WEIGHTS/'align.safetensors',metadata={'step':str(i)})
    del f,z,gt
    net=model()
    report=dict(scale=float(scale),step=step,steps=1200,
                params=sum(p.numel() for p in net.parameters()),splits={})
    for name in ['train','val','test']:
        subset=select(name)
        f,z,gt,cam=samples(subset,rig)
        pred=predict(net,f,z)
        group={}
        for k,mask in [('all',slice(None)),('front3',(cam==0)|(cam==1)|(cam==6))]+[(s,cam==c) for c,s in enumerate(rig.cams[j]['channel'] for j in range(7))]:
            group[k]={tag:metrics(p[mask],gt[mask]) for tag,p in [('raw',z),('scale',z*scale),('align',pred)]}
        report['splits'][name]=dict(cameras=group,images=len(subset),
                    sweeps=len(subset)//7,offset=float(np.mean([r['mean_dt_ms'] for r in subset])))
        print(name,group['all'],group['front3'])
    save('depth',report)
    print('complete',step)


if __name__=='__main__':main()

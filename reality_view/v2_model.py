"""RGB-space hole completion on top of FlashRender. All model inputs are source-derived."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import math


def rgb(x):
    return x.to('cuda',non_blocking=True).float().permute(0,3,1,2)/255.


def byte(x):
    return x.detach().clamp(0,1).mul(255).round().byte().permute(0,2,3,1).cpu()


@torch.no_grad()
def prepare(src,uv,z_target,intr,prior=None,drop=None):
    """Never pass target, simulator depth or its occlusion labels into this function."""
    src=rgb(src)
    t,_,h,w=src.shape
    fx,fy,cx,cy=map(float,intr)
    z=z_target.to(src.device)
    valid=z.isfinite().unsqueeze(1)
    if drop is not None:
        valid=valid & (~drop.to(src.device))
    grid=uv.to(src.device)
    valid=valid & grid.isfinite().all(-1).unsqueeze(1)
    # Match OpenCV INTER_LINEAR's five fractional bits.
    grid=(grid*32).round()/32
    grid=(grid+.5)*grid.new_tensor([2/w,2/h])-1
    known=F.grid_sample(src,grid,align_corners=False,padding_mode='border')
    known=(known*255+.5).floor()/255
    known=torch.where(valid,known,0.)
    inv=torch.where(valid,(5/z[:,None].clamp_min(.5)).clamp(max=1.),0.)

    # Warp rays with several plausible depths, including a ground plane.
    ys,xs=torch.meshgrid(torch.arange(h,device=src.device),torch.arange(w,device=src.device),indexing='ij')
    x,y=(xs+.5-cx)/fx,(ys+.5-cy)/fy
    c,s=math.cos(math.radians(10)),math.sin(math.radians(10))
    den=c-s*y
    hor=(s+c*y)
    u=2*(fx*x/den+cx)/w-1
    def plane(inv_z):
        v=2*(fy*(hor-1.5*inv_z)/den+cy)/h-1
        coords=torch.stack([u,v],2).unsqueeze(0).expand(t,-1,-1,-1)
        return F.grid_sample(src,coords,align_corners=False,padding_mode='border')
    sky=plane(0.)
    mid=plane(1/28.)
    near=plane(1/10.)
    ground=plane(hor.clamp_min(0)/2.95)
    # Source colour at the two vertical support boundaries. All sensors are rectified.
    row=ys[None,None].expand(t,1,-1,-1)
    upper=torch.where(valid,row,-1).cummax(2).values
    lower=torch.where(valid,row,h).flip(2).cummin(2).values.flip(2)
    def neighbor(index):
        point=torch.cat((known,inv),1).gather(2,index.clamp(0,h-1).expand(-1,4,-1,-1))
        ok=(index>=0)&(index<h)
        return torch.where(ok,point[:,:3],sky),point[:,3:],((row-index).abs()/(.25*h)).clamp(max=1)
    top,ti,td=neighbor(upper)
    bottom,bi,bd=neighbor(lower)
    # The baseline with no generated prior is usable during cold start.
    geom=torch.where((hor>0.085)[None,None],ground,sky)
    generated=rgb(prior) if prior is not None else geom
    cand=torch.stack([generated,sky,mid,near,ground,top,bottom],1)
    maps=torch.cat([known,valid.float(),inv,ti,bi,td,bd,
                    hor[None,None].expand_as(inv),x[None,None].expand_as(inv),
                    torch.full_like(inv,float(prior is not None))],1)
    inp=torch.cat([cand.flatten(1,2),maps],1)
    assert inp.shape[1]==33
    return dict(valid=valid,known=known,geom=geom,proposals=cand,inputs=inp)


def conv(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride=stride,padding=1,bias=False),
                         nn.GroupNorm(4,b),nn.SiLU())


class HoleDecoder(nn.Module):
    """Select and refine RGB proposals using a causal, two-frame U-Net."""
    def __init__(self):
        super().__init__()
        self.first=nn.Sequential(conv(33,24,2),conv(24,24))
        self.second=nn.Sequential(conv(24,40,2),conv(40,40))
        self.third=nn.Sequential(conv(40,64,2),conv(64,64))
        self.time=nn.Sequential(conv(128,64),conv(64,64))
        self.up1=nn.Sequential(conv(104,40),conv(40,40))
        self.up2=nn.Sequential(conv(64,32),nn.Conv2d(32,10,3,padding=1))
        nn.init.zeros_(self.up2[-1].bias)
        nn.init.normal_(self.up2[-1].weight,std=.005)

    def forward(self,d):
        def resize(q):
            return F.interpolate(q,scale_factor=2,mode='bilinear',align_corners=False)
        a=self.first(d['inputs'].contiguous(memory_format=torch.channels_last))
        b=self.second(a)
        c=self.third(b)
        # Reset at sequence boundaries. No prior window's labels can enter the state.
        previous=torch.cat([c[:1],c[:-1]],0)
        f=self.time(torch.cat([c,previous],1))
        g=self.up1(torch.cat([b,resize(f)],1))
        raw=resize(self.up2(torch.cat([a,resize(g)],1))).float()
        weights=raw[:,:7].softmax(1)
        hallucinated=(d['proposals']*weights.unsqueeze(2)).sum(1)+.12*raw[:,7:].tanh()
        out=torch.where(d['valid'],d['known'],hallucinated.clamp(0,1))
        return out,weights


def full_video(net, data, k, n, prior=None, block=9):
    """One-frame overlap yields identical temporal context at block boundaries."""
    output={k:[] for k in ('v2','warp','analytic','flash_weight')}
    for start in range(0,n,block):
        left=max(0,start-1)
        sl=slice(left,min(start+block,n))
        keep=slice(start-left,None)
        p=prepare(data['src'][sl],data['uv'][sl],data['z_target'][sl],k,
                  None if prior is None else prior[sl])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out,w=net(p)
        assert torch.equal(out*p['valid'],p['known'])
        values={'v2':out,'warp':p['known'],'analytic':torch.where(p['valid'],p['known'],p['geom']),
                'flash_weight':w[:,0:1]}
        for name,x in values.items():
            output[name].append(byte(x[keep]))
    return {k:torch.cat(v).numpy() for k,v in output.items()}


class Perceptual(nn.Module):
    """Frozen spatial DINOv3 features from DepthPro2-S, before its temporal attention."""
    def __init__(self):
        super().__init__()
        from depth_pro_2 import DepthPro2
        model=DepthPro2.from_pretrained(str(Path.home()/'depth-pro-2/DepthPro2-S'),
                                       strict=True,precision=torch.bfloat16)
        self.enc=model.encoder
        assert min(self.enc.cross_frame_blocks)>=5
        self.enc.blocks=self.enc.blocks[:5]
        self.requires_grad_(False).eval()
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,x):
        # Keep full resolution. Evaluate the first, middle and last frames.
        x=(x[::4]-self.mean)/self.std
        rope=self.enc.rope.get_embed(shape=(x.shape[-2]//16,x.shape[-1]//16))
        tokens=self.enc.embed(x)
        maps=[]
        for i,layer in enumerate(self.enc.blocks):
            tokens=layer(tokens,rope=rope)
            if i in (2,4):
                maps.append(F.normalize(tokens[:,self.enc.num_prefix_tokens:].float(),dim=-1))
        return maps


def weighted(x,mask):
    return (x*mask).sum()/(mask.sum()*x.shape[1]).clamp_min(1)


def losses(pred,gt,mask,supervised,features):
    """Losses only see supported labels. Real supervision is artificial masking."""
    err=(pred-gt)*supervised
    photo=weighted(err.abs(),mask)
    ex=err[:,:,:,1:]-err[:,:,:,:-1]
    ey=err[:,:,1:,:]-err[:,:,:-1,:]
    edge=.5*(weighted(ex.abs(),torch.maximum(mask[:,:,:,1:],mask[:,:,:,:-1])
                        *supervised[:,:,:,1:]*supervised[:,:,:,:-1])
             +weighted(ey.abs(),torch.maximum(mask[:,:,1:,:],mask[:,:,:-1,:])
                        *supervised[:,:,1:,:]*supervised[:,:,:-1,:]))
    temporal=weighted((err[1:]-err[:-1]).abs(),torch.maximum(mask[1:],mask[:-1])
                      *supervised[1:]*supervised[:-1])
    # Match only patches intersecting the hole, neutral and identical context outside labels.
    chosen=F.max_pool2d(mask[::4],16,16).flatten(1)
    context=gt.detach()
    ref=features(context)
    actual=features(torch.where(mask.bool(),pred,context))
    perceptual=sum(((1-(a*b).sum(2))*chosen).sum()/chosen.sum().clamp_min(1)
                   for a,b in zip(actual,ref))/len(ref)
    total=photo+.40*edge+.22*perceptual+.25*temporal
    return total,torch.stack([photo,edge,perceptual,temporal]).detach()


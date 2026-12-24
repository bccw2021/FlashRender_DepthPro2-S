"""Causal geometry for the +1.5m / -10deg follow view. Does not import a teacher."""
import math
import torch
import torch.nn.functional as F

S,C=math.sin(math.radians(10)),math.cos(math.radians(10))
LAGS=(1,4,8)


def sample(a,grid):
    return F.grid_sample(a,grid,align_corners=False,padding_mode='border')


def normalized_fill(color,weight,default):
    """Multi-scale normalized convolution. Back off to a coarser scale at gaps."""
    data=torch.cat((color*weight,weight),1)
    levels=[]
    while min(data.shape[-2:])>=4:
        data=F.avg_pool2d(data,2,ceil_mode=True)
        levels.append(data)
    val=default
    for q in reversed(levels):
        alpha=q[:,3:].clamp(0,1)
        up=F.interpolate(val,size=q.shape[-2:],mode='bilinear',align_corners=False)
        val=up+(q[:,:3]-alpha*up)/(alpha+.06)
    return F.interpolate(val,size=color.shape[-2:],mode='bilinear',align_corners=False)


def relative(c2w,i,j):
    # Source i -> source j
    r=c2w[j,:3,:3].transpose(1,2)
    return r@c2w[i,:3,:3], (r@(c2w[i,:3,3]-c2w[j,:3,3])[:,:,None])


def history(src,z,poses,intr,xyz,valid,lags,gated,memory=None):
    """Forward splat historical raw RGB, never a previously hallucinated output."""
    t,_,h,w=src.shape
    fx,fy,cx,cy=intr
    n=h*w
    pixels=z.new_zeros((t,3,h,w))
    reliability=z.new_zeros((t,1,h,w))
    risk=torch.zeros_like(reliability)
    rejected=torch.zeros_like(valid,dtype=torch.int32)
    if lags is None:return pixels,reliability,risk,rejected.bool()
    # In streaming mode only the new frame needs a new risk map.
    streaming=memory is not None
    if streaming:
        assert t==1
        prev=memory[-1] if memory else (src,z,poses)
        R=prev[2][:,:3,:3].transpose(1,2)
        b=R@(poses[:,:3,3:]-prev[2][:,:3,3:])
        R=R@poses[:,:3,:3]
        previous=torch.cat([prev[0],prev[1][:,None]],1)
    else:
        indices=torch.arange(t,device=z.device)
        R,b=relative(poses,indices,(indices-1).clamp_min(0))
        previous=torch.cat([src,z[:,None]],1).roll(1,0)
    # The disagreement includes occlusion and depth noise, not only motion.
    points=R@xyz+b
    oldz=points[:,2].clamp_min(.1)
    uu=fx*points[:,0]/oldz+cx
    vv=fy*points[:,1]/oldz+cy
    grid=torch.stack([uu*(2/w)-1,vv*(2/h)-1],2).reshape(t,h,w,2)
    old=sample(previous,grid)
    depth_dis=(old[:,3]-oldz.view(t,h,w)).abs()/oldz.view(t,h,w)
    rgb_dis=(src-old[:,:3]).abs().mean(1)
    motion=((depth_dis-.07)*5+(rgb_dis-.05)*5).clamp(0,1)
    if not memory:motion[0]=0.
    motion=F.max_pool2d(motion[:,None],5,1,2)[:,0]
    cur=torch.cat((src,z[:,None],motion[:,None]),1)
    for lag in lags:
        if streaming:
            if lag>len(memory):continue
            source,_,pose,points0,motion0=memory[-lag]
            R=poses[:,:3,:3].transpose(1,2)
            b=R@(pose[:,:3,3:]-poses[:,:3,3:])
            R=R@pose[:,:3,:3]
            dst=slice(None)
        else:
            if lag>=t:continue
            R,b=relative(poses,indices[:-lag],indices[lag:])
            source,points0,motion0=src[:-lag],xyz[:-lag],motion[:-lag]
            dst=slice(lag,None)
        length=len(source)
        old=R@points0+b
        x,y,zs=old.unbind(1)
        zt=S*(y+1.5)+C*zs
        yt=C*(y+1.5)-S*zs
        u=fx*x/zt.clamp_min(.1)+cx
        v=fy*yt/zt.clamp_min(.1)+cy
        hit=(zt>.5)&(zt<85)&(zs>.5)&(u>=0)&(u<w)&(v>=0)&(v<h)
        dest=(v.long()*w+u.long()).clamp_(0,n-1)
        # Reject inconsistent foreground. A previously visible background can
        # legitimately be hidden by a nearer obstacle in the current source.
        su=fx*x/zs.clamp_min(.1)+cx
        sv=fy*y/zs.clamp_min(.1)+cy
        sight=(su>=0)&(su<w)&(sv>=0)&(sv<h)
        now=sample(cur[dst],torch.stack([su*(2/w)-1,sv*(2/h)-1],2).view(length,h,w,2)).flatten(2)
        err=(now[:,:3]-source.flatten(2)).abs().mean(1)
        ratio=(now[:,3]-zs)/zs.clamp_min(.5)
        oldrisk=motion0.flatten(1)
        same=(ratio.abs()<.14)&(err<.13)
        behind=(ratio<-.17)&(zs>8)&(oldrisk<.35)
        ok=sight&(same|behind)
        if gated:
            ok=ok&((oldrisk<.72)|(same&(err<.045)))&~((zs<12)&(now[:,4]>.55)&~same)
        else:
            ok=torch.ones_like(ok)
        # A deterministic key combines quantized depth and the flat source index.
        key=(zt.clamp(0,100)*1000).long()*n+torch.arange(n,device=z.device)
        sentinel=101000*n
        keys=dest.new_full((length,n),sentinel)
        keys.scatter_reduce_(1,dest,torch.where(hit&ok,key,sentinel),reduce='amin')
        chosen=keys.remainder(n)
        exists=(keys!=sentinel).view(length,1,h,w)&~valid[dst]
        quality=(1.-.32*behind.float()-.18*oldrisk).gather(1,chosen).view_as(exists)
        quality=quality*exists*(1.-.025*lag)
        new=quality>reliability[dst]
        rgb=source.flatten(2).gather(2,chosen[:,None].expand(-1,3,-1)).view(length,3,h,w)
        pixels[dst]=torch.where(new,rgb,pixels[dst])
        reliability[dst]=torch.maximum(reliability[dst],quality)
        if gated:
            rejected[dst].view(length,n).scatter_reduce_(1,dest,(hit&~ok).int(),reduce='amax')
    if streaming:memory.append((src,z,poses,xyz,motion))
    risk=motion[:,None]
    return pixels,reliability,risk,rejected.bool()&~valid


@torch.no_grad()
def prepare(src,z,uv,z_target,src_pose,k,*,mode='full',memory=None):
    """T sequential source frames. All coordinates refer to the same RGB crop."""
    if mode not in ('full','ungated','single','no_history','unsafe_planes'):raise ValueError(mode)
    src=src.cuda().permute(0,3,1,2).float()/255
    t,_,h,w=src.shape
    z=z.cuda().float().nan_to_num(1000.).clamp(.1,1000)
    zt=z_target.cuda().float()
    fx,fy,cx,cy=map(float,k)
    grid=uv.cuda().float()
    valid=(zt.isfinite()&grid.isfinite().all(-1))[:,None]
    grid=((grid*32).round()/32+.5)*grid.new_tensor([2/w,2/h])-1
    known=(sample(src,grid)*255+.5).floor()/255
    known=torch.where(valid,known,0.)
    inv=torch.where(valid,(5/zt[:,None].clamp_min(.5)).clamp(max=1.),0.)
    yy,xx=torch.meshgrid(torch.arange(h,device=z.device),torch.arange(w,device=z.device),indexing='ij')
    x,y=(xx+.5-cx)/fx,(yy+.5-cy)/fy
    den=C-S*y
    hor=S+C*y
    xyz=torch.stack([z*x,z*y,z],1).flatten(2)
    hist,confidence,motion,rejected=history(src,z,src_pose.cuda().float(),k,xyz,valid,
                                           None if mode=='single' else (() if mode=='no_history' else LAGS),mode!='ungated',memory)
    projected=torch.cat((src,z[:,None],motion),1)
    u=2*(fx*x/den+cx)/w-1
    def plane(inv_z):
        v=2*(fy*(hor-1.5*inv_z)/den+cy)/h-1
        coords=torch.stack([u,v],2).unsqueeze(0).expand(t,-1,-1,-1)
        sample_view=sample(projected,coords)
        return sample_view[:,:3],sample_view[:,3:4],sample_view[:,4:],((u.abs()<1)&(v.abs()<1))[None,None]
    sky,zs,risk,frame=plane(0.)
    far,zf,frisk,fok=plane(1/23.)
    ground,zg,grisk,gok=plane(hor.clamp_min(0)/2.95)
    # Depth compatibility prevents near subjects being sampled a second time
    # at distant depths merely because a target location has no mesh support.
    sky_ok=frame&(zs>27)&(risk<.80)
    far_ok=fok&(zf>14)&(frisk<.75)
    road_ok=gok&(hor>.065)&(zg*hor>2.15*den)&(grisk<.95)
    if mode=='unsafe_planes':
        sky_ok=frame.expand_as(valid)
        far_ok=fok.expand_as(valid)
        road_ok=(gok&(hor>.065)).expand_as(valid)
    anchors=torch.where(valid,known,torch.where(sky_ok,sky,torch.where(road_ok,ground,far)))
    support=valid|sky_ok|road_ok|far_ok
    bg_weight=torch.where(valid,(1-1.8*inv).clamp(.02,1),support.float())
    base=normalized_fill(anchors,bg_weight,src.mean((2,3),keepdim=True))
    local=normalized_fill(known,valid.float(),src.mean((2,3),keepdim=True))
    # Invalid planes are hidden from the student, including its input features.
    stack=torch.stack([torch.where(sky_ok,sky,base),torch.where(far_ok,far,base),
                       torch.where(road_ok,ground,base),base,local,
                       torch.where(confidence>0,hist,base)],1)
    sensors=torch.cat([known,valid.float(),inv,sky_ok.float(),far_ok.float(),road_ok.float(),
                       confidence, risk, (5/zs.clamp_min(.5)).clamp_max(1.),rejected.float(),
                       hor[None,None].expand_as(inv),x[None,None].expand_as(inv)],1)
    features=torch.cat([stack.flatten(1,2),sensors],1)
    assert features.shape[1]==32
    return dict(inputs=features,known=known,valid=valid,proposals=stack,confidence=confidence,
                rejected=rejected,motion=risk,skip=~sky_ok&~valid)


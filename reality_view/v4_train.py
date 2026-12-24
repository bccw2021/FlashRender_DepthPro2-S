"""Detail restoration, class-balanced supervision and perceptual matching."""
import torch
import torch.nn.functional as F
from v2_model import losses,Perceptual
from v3_train import rgb
import os
from v4_fit import fit
from v4_render import load,Motion,Detail,prepare,inputs


refine=os.environ.get("V4_REFINE")=="1"


def objective(net,d,r,labels):
    target=rgb(d['target'])
    c=prepare(motion,inputs(d),r['K'],refine=refine)
    pred=net(c)
    err=pred-target
    lab=labels[1][:,None]
    mask=(~c['valid'] & (lab!=255)).float()
    cars=((lab==3)|(lab==4)).float()
    outline=F.max_pool2d(cars,7,1,3)+F.max_pool2d(-cars,7,1,3)
    def region(region,minimum=250.):
        weights=mask*region
        return (err.abs().mean(1,keepdim=True)*weights).sum()/weights.sum().clamp_min(minimum)
    loss,stats=losses(pred,target,mask,torch.ones_like(mask),perceptual)
    lights=region(F.max_pool2d((lab==1).float(),3,1,1))
    lanes=region(F.max_pool2d((lab==2).float(),3,1,1))
    borders=region(outline)
    body=region(cars)
    loss=loss+.135*lights+.10*lanes+.20*borders+.13*body
    risk=stats[0]
    if 'ghost' in d:
        risk=region(d['ghost'].cuda()[:,None])
        if refine:
            # Emphasize truth over the perceptual texture in the ambiguous zone.
            loss=.45*loss+.55*stats[0]+1.15*risk+.32*region(lab==4)+.18*stats[3]
        else:loss=loss+.38*risk
    return loss,dict(score=255*loss,hole=255*stats[0],border=255*borders,
                     light=255*lights,marking=255*lanes,perceptual=stats[2],dt=255*stats[3])


if __name__=='__main__':
    torch.manual_seed(147)
    motion=load(Motion(),'motion')
    perceptual=Perceptual().cuda().eval()
    if refine:
        net=load(Detail(),'detail').requires_grad_(True).train()
        fit('refine',net,objective,.00027)
    else:fit('detail',Detail(),objective,.00145)

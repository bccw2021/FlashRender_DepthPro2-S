"""Supervise semantic segmentation and independent velocity before filling holes."""
import torch
import torch.nn.functional as F
from v4_fit import fit
from v4_network import pair,observations,Motion


def objective(net,d,r,labels):
    source,_,v=labels
    x,_=pair(*observations(d),r['K'])
    logits,pred=net(x)
    m=source[:,1::2,1::2]
    target=(m==3).long()+2*(m==4).long()
    target[m==255]=-1
    v=v[:,1::2,1::2].permute(0,3,1,2).float()/8
    fg=(target>0)
    prob=1-logits.softmax(1)[:,0]
    ce=F.cross_entropy(logits,target,weight=logits.new_tensor([1.,2.,2.]),ignore_index=-1)
    dice=1-2*(prob*fg).sum()/((prob*(target>=0)).sum()+fg.sum()).clamp_min(1)
    diff=(pred-v).abs().mean(1)
    mae=(diff*fg).sum()/fg.sum().clamp_min(1)
    loss=ce+.6*dice+.085*mae
    with torch.no_grad():
        guess=(prob>.5)&(target>=0)
        iou=(guess&fg).sum()/(guess|fg).sum().clamp_min(1)
    return loss,dict(score=1-iou+.035*mae,iou=iou,axis_mae=mae)


if __name__=='__main__':
    torch.manual_seed(7623)
    fit('motion',Motion(),objective,.0014,epochs=2)

"""Evaluate AV2 front-end separately from high-view color reconstruction."""
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
import torch
from v9_common import *
from v9_boxes import model,features
from v9_tracks import detections


def associate(ids,boxes,mask,det):
    if not len(boxes) or not det:return []
    gt=boxes[:,0].astype(int)
    grid=np.bincount((ids*32+mask).ravel(),minlength=(int(ids.max())+1)*32).reshape(-1,32)
    both=grid[gt,1:len(det)+1]
    union=grid[gt].sum(1)[:,None]+grid[:,1:len(det)+1].sum(0)[None]-both
    iou=both/np.maximum(union,1)
    rows=[]
    for a,b in zip(*linear_sum_assignment(-iou)):
        if iou[a,b]<.30:continue
        pred=det[b][1]
        lab=boxes[a]
        heading=pred[9:11]/max(np.linalg.norm(pred[9:11]),1e-7)
        delta=np.degrees(np.arccos(np.clip(np.dot(heading,lab[9:11]),-1.,1.)))
        rows.append(dict(id=int(gt[a]),j=int(b+1),iou=float(iou[a,b]),center=float(np.linalg.norm(lab[1:4]-pred[1:4])),
                    size=float(abs(lab[4:7]-pred[4:7]).mean()),yaw=float(delta),
                    velocity=float(np.linalg.norm(lab[7:9]-pred[7:9])) if lab[11] else None,
                    speed=float(np.linalg.norm(lab[7:9])) if lab[11] else None))
    return rows


def summary(rows):
    den=sum(r['labels'] for r in rows)
    found=sum(r['found'] for r in rows)
    pairs=sum((r['pairs'] for r in rows),[])
    motion=[p for p in pairs if p['speed'] is not None and p['speed']>1]
    return dict(labels=den,found=found,matches=len(pairs),recall=len(pairs)/max(den,1),precision=len(pairs)/max(found,1),
        moving=len(motion),moving_epe=float(np.mean([p['velocity'] for p in motion])) if motion else None,
        **{k:float(np.mean([p[k] for p in pairs if p[k] is not None])) if pairs else None for k in ['center','size','yaw','velocity','iou']})


@torch.inference_mode()
def main():
    rig=rigs()['av2']
    net=model()
    rows=[]
    for r in load('labels')['rows']:
        if r['split']=='train':continue
        c,i=r['c'],r['i']
        v=[rig.get(c,j) for j in [i-1,i]]
        x,_=features(*(np.stack([q[j] for q in v]) for j in [0,1,3]),rig.k[c])
        pred=net(x[-1:])[0].permute(1,2,0).cpu().numpy()
        mask,det=detections(pred)
        with np.load(ROOT/'labels'/(r['key']+'.npz')) as a:
            pairs=associate(a['ids'],a['boxes'],mask,det)
        rows.append(dict(key=r['key'],split=r['split'],labels=r['boxes'],found=len(det),pairs=pairs))
        if c in (0,1,6) and r['split']=='test':
            write(ROOT/'eval'/(r['key']+'.npz'),mask=mask,boxes=np.array([s[1] for s in det]))
    groups={k:summary([r for r in rows if r['split']==k]) for k in ('val','test')}
    save('detection',dict(groups=groups,rows=rows))
    print('complete',groups)


if __name__=='__main__':main()

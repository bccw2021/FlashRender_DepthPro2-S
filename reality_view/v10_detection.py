"""Fit thresholds only on validation. Score unseen drives and the V9 time split separately."""
from functools import partial
import cv2
import torch
from v10_common import *
from v10_boxes import model,real_input
from v9_boxes import model as original
from v9_detection import associate,summary
from v9_tracks import detections,CAP


def decode(p,score=.1,boundary=.5):
    fg=p[...,0]>score
    # Separate touching instances at predicted boundaries or sizeable center-depth jumps.
    sep=p[...,11]>boundary
    z=p[...,3]
    for axis in (0,1):
        y,x=(slice(1,None),slice(None)) if axis==0 else (slice(None),slice(1,None))
        sep[y,x]|=np.abs(np.diff(z,axis=axis))>1.6+.14*z[y,x]
    n,cc,stats,_=cv2.connectedComponentsWithStats((fg&~sep).astype('uint8'),8)
    keep=[]
    for j in np.argsort(-stats[1:,-1])[:CAP-1]+1:
        x,y,w,h,count=stats[j]
        if count<7:break
        q=p[y:y+h,x:x+w][cc[y:y+h,x:x+w]==j]
        a=q[::max(1,count//300),:11].mean(0)
        if 1<a[3]<55 and a[0]>=score+.28:keep.append((j,a,count))
    lut=np.zeros(n,'uint8')
    for i,(j,_,_) in enumerate(keep):lut[j]=i+1
    ids=lut[cc]
    if keep:
        # Restore only adjacent foreground, never dilate onto background.
        fringe=sep&fg
        ids[fringe]=cv2.dilate(ids,np.ones((3,3),'uint8'))[fringe]
    return ids,keep


def decoder():
    return partial(decode,**load('settings')['chosen'])


def aggregate(rows):
    d=summary(rows)
    d['f1']=2*d['matches']/max(1,d['labels']+d['found'])
    d['fg_iou']=sum(r['inter'] for r in rows)/max(1,sum(r['union'] for r in rows))
    return d


def score_frame(r,pred,data,fn,save_mask=False):
    gt,boxes=data
    ids,det=fn(pred)
    pairs=associate(gt,boxes,ids,det)
    rec=dict(key=r['key'],rig=r['rig'],group=r['group'],labels=r['boxes'],found=len(det),pairs=pairs,
             inter=int(((gt>0)&(ids>0)).sum()),union=int(((gt>0)|(ids>0)).sum()))
    return rec,ids


def shared(rows):
    maps={m:{(r['key'],p['id']):p for r in rs for p in r['pairs']} for m,rs in rows.items() if m in ('v9','full')}
    common=maps['full'].keys()&maps['v9'].keys()
    return {m:summary([dict(labels=len(common),found=len(common),pairs=[v[k] for k in sorted(common)])]) for m,v in maps.items()}


@torch.inference_mode()
def main():
    cams=cameras()
    labels=load('labels')['rows']
    full=model()
    val=[]
    for r in labels:
        if r['group'] not in ('legacy_val','dev'):continue
        x=real_input(r,cams[r['rig']])
        val.append((r,full(x[None])[0].permute(1,2,0).cpu().numpy(),targets(r)))
    grid=[]
    for threshold in (-.8,-.4,0.,.4,.8,1.2):
        for edge in (.0,1.5,99.):
            cfg=dict(score=threshold,boundary=edge)
            records=[score_frame(*s,partial(decode,**cfg))[0] for s in val]
            stats={k:aggregate([r for r in records if r['group']==k]) for k in ('legacy_val','dev')}
            value=np.mean([d['f1']+.15*d['fg_iou'] for d in stats.values()])
            grid.append(dict(settings=cfg,value=float(value),stats=stats))
    chosen=max(grid,key=lambda a:a['value'])['settings']
    save('settings',dict(chosen=chosen,grid=grid))
    print('frozen validation choice',chosen)
    nets={'v9':original(),'legacy':model(name='legacy'),'full':full}
    methods={k:[] for k in nets}
    fn=decoder()
    for r in labels:
        if r['group'] not in ('legacy_test','test','extra'):continue
        x=real_input(r,cams[r['rig']])
        gt=targets(r)
        masks={}
        for key,net in nets.items():
            p=net(x[None])[0].permute(1,2,0).cpu().numpy()
            a,mask=score_frame(r,p,gt,detections if key=='v9' else fn)
            masks[key]=mask
            methods[key].append(a)
        write(ROOT/'eval'/(r['key']+'.npz'),**masks)
    groups={}
    for name in ['legacy_test','test','extra','new']:
        chosen_rows={k:[q for q in v if (q['group']==name or name=='new' and q['group']!='legacy_test')] for k,v in methods.items()}
        if not chosen_rows['v9']:continue
        groups[name]=dict(methods={k:aggregate(v) for k,v in chosen_rows.items()},common=shared(chosen_rows))
        print(name,groups[name]['methods'])
    assert groups['legacy_test']['methods']['v9']['matches']==load9('detection')['groups']['test']['matches']
    save('detection',dict(groups=groups,rows=methods))
    print('complete')


if __name__=='__main__':main()

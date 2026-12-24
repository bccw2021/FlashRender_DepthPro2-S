"""Validation intervention with sparse AV2 proxy check on the fraction of additional memory color."""
from v8_net import *
from v8_evaluate import run
from camera import offset

ALPHAS=(0.,.10,.25,.50,1.)


def proxy(r,rig):
    # Unproject sparse virtual hits. Only use hits also supported by a center-camera
    # return at the same depth, to reject disocclusions without measured color.
    with np.load(ROOT/'lidar'/('%03d.npz'%r['n'])) as a:
        hi,z=a['hi'],a['hz']
        sensor=np.zeros(H*W,dtype='float32')
        sensor[a['ix0']]=a['z0']
    fx,fy,cx,cy=rig.k[0]
    high=np.stack([(hi%W+.5-cx)*z/fx,(hi//W+.5-cy)*z/fy,z],1)
    t=offset(1.5,10.)
    p=high@t[:3,:3].T+t[:3,3]
    x=np.floor(fx*p[:,0]/p[:,2]+cx).astype('int32')
    y=np.floor(fy*p[:,1]/p[:,2]+cy).astype('int32')
    keep=(x>=0)&(x<W)&(y>=0)&(y<H)
    ix=hi[keep]
    q=(x+y*W)[keep]
    zz=p[keep,2]
    candidates=[]
    for dx,dy in [(0,0),(0,1),(0,-1),(1,0),(-1,0)]:
        s=q+dx+dy*W
        bad=(s<0)|(s>=W*H)|(np.abs(s%W-q%W)>1)
        err=abs(sensor[s.clip(0,H*W-1)]/zz-1)
        candidates.append(np.where(bad,10.,err))
    pick=np.argmin(candidates,0)
    ref=q+np.array([0,W,-W,1,-1])[pick]
    ok=np.min(candidates,0)<.02
    return ix[ok],rig.get(0,r['i'])[0].reshape(-1,3)[ref[ok]]


def real():
    rig=rigs()['av2']
    with np.load(ROOT/'eval/high_av2.npz') as a:
        pred,m,a8=a['learned'],a['memory'],a['count']>0
    with np.load(V7/'eval/high_av2.npz') as a:
        v7,side=a['joint'],a['mask']
    report={}
    for sel in ['val','test']:
        errors=np.zeros(len(ALPHAS))
        raw,total=0,0
        for r in load('lidar'):
            if r['split']!=sel or r['c']!=0:continue
            ix,y=proxy(r,rig)
            i=r['i']
            f=(a8[i]&~side[i]).ravel()[ix]
            y=y[f].astype('float32')
            keys=ix[f]
            a,b,c=[arr[i].reshape(-1,3)[keys].astype('float32') for arr in (v7,pred,m)]
            raw+=np.abs(a-y).sum()
            total+=len(y)
            for j,v in enumerate(ALPHAS):
                errors[j]+=np.abs(np.rint(b*(1-v)+c*v)-y).sum()
        assert total>0
        report[sel]=dict(n=total,v7=float(raw/(3*total)),errors=(errors/(3*total)).tolist())
    return report


@torch.inference_mode()
def main():
    net=network('temporal')
    loss=np.zeros((len(ALPHAS),3))
    den=np.zeros(3)
    base=0.
    for r in dataset('val'):
        key=r['id']
        x=np.load(ROOT/'data'/(key+'.x.npy'))
        y=run(net,x)
        with np.load(ROOT/'data'/(key+'.truth.npz')) as a:gt=a['target']
        h=x[...,6]>0
        m=(x[...,11]>0)&(x[...,7]==0)
        d=h[1:]|h[:-1]
        den+=[m.sum(),h.sum(),d.sum()]
        base+=np.abs(x[...,3:6].astype('int16')-gt)[m].sum()
        for j,alpha in enumerate(ALPHAS):
            out=y.copy()
            out[m]=np.rint(y[m]*(1-alpha)+x[...,8:11][m]*alpha)
            err=out.astype('int16')-gt
            loss[j]+=[abs(err)[m].sum(),abs(err)[h].sum(),abs(np.diff(err,axis=0))[d].sum()]
    report=dict(fractions=ALPHAS,sim=dict(n=int(den[0]),v7=float(base/(3*den[0])),errors=(loss/(3*den)).tolist()),proxy=real())
    save('audit',report)
    print(report)


if __name__=='__main__':main()

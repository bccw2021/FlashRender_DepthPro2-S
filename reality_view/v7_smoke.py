"""Exercise the raw-camera streaming API on a GB10 with held-out AV2 inputs."""
import hashlib
from v7_common import Rig, load, save, np
from v7_high import Stream7, models, network, depth_model, inputs_at, image


def main():
    meta=next(r for r in load('rigs') if r['name']=='av2')
    rig=Rig(meta)
    stream=Stream7(models(),network('joint'),depth_model())
    def sensor(c,i):
        return int(rig.ts[c][i]),image(meta,c,i),rig.k[c],rig.poses[c][i]
    def frames(i):
        return [sensor(0,i)]+[sensor(*s[:2]) if s else None for s in inputs_at(rig,i)]
    def reject(reason,*args):
        old={k:v[0] for k,v in stream.recent.items()}
        try:stream.step(*args)
        except ValueError as err:assert reason in str(err)
        else:raise AssertionError(reason)
        assert old=={k:v[0] for k,v in stream.recent.items()}
    bench=load('benchmark')
    for i,digest in enumerate(bench['digests']):
        c,l,r=frames(i)
        if i==3:
            reject('future',c,l,sensor(len(rig.cams)-1,i+2))
            reject('advance',frames(i-1)[0])
            reject('RGB',c,l,(r[0],r[1][:-1],*r[2:]))
        out=stream.step(c,l,r)
        assert hashlib.sha256(out['joint'].tobytes()).hexdigest()==digest
    result={'identical':len(bench['digests']),'rejected':['future','duplicate center','bad shape']}
    for i,test in enumerate(['left','right','missing','stale','restored'],len(bench['digests'])):
        c,l,r=frames(i)
        if test=='left':r=None
        if test=='right':l=None
        if test=='missing':l=r=None
        if test=='stale':_,l,r=frames(i-5)
        out=stream.step(c,l,r)
        n=int(out['mask'].sum())
        assert (n==0)==(test in ('missing','stale'))
        if not n:assert np.array_equal(out['base'],out['joint'])
        result[test]=n
    save('smoke',result)
    print('complete',result)


if __name__=='__main__':main()

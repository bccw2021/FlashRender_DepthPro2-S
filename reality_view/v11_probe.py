import torch
from v11_build import *
@torch.inference_mode()
def check():
    runner=engine((model(),aligner()))
    cam=cameras()['log13']
    for i in range(38):
        stamp,v=real_views(cam,i)
        rgb,z,pred=runner.front.step(v)
        poses=np.stack([s[3].copy() for s in v if s is not None])
        masks,states=runner.tracker.update(pred,v,stamp)
        assert np.array_equal(poses,np.stack([s[3] for s in v if s is not None]))
        for k,s in states.items():
            old=runner.tracker.unfitted[k]
            if np.linalg.norm(old['x']-s['x'])>.901:
                print(i,k,'old',old['x'],'fit',s['x'],'sample',runner.tracker.history[k][-1][1])
                print('history',np.stack([e[1] for e in runner.tracker.history[k]]))
                for j,pair in enumerate(masks):
                    if pair:
                        for o in pair[1]:
                            if o['id']==k:print('sensor',j,o)
                raise AssertionError('excessive position update')
    print('done')
check()

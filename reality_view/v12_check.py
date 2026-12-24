"""Independent CPU checks of splits, dataflow, matched comparisons and videos."""
from collections import Counter
import hashlib
import json
import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from reality_view.adapter import inject_target
from v12_vision import OUT,WEIGHTS,MID,dataset,sha,ImageTokens,read
from v12_train import SpatialBridge,V1
from v12_report import KEYS,MEDIA,load
from mid_data import DELTA


@torch.no_grad()
def bridges():
    sample=read(MID/'pairs/city.pt')
    geo=(sample['taps'].float().unsqueeze(1).unbind(0),sample['uv'][None],sample['z_target'][None])
    img=ImageTokens().eval()
    img.load_state_dict(load_file(WEIGHTS/'vision.safetensors'))
    vision=img(geo[0])
    assert vision.shape==(1,257,1280) and torch.isfinite(vision).all()
    changed=[x.clone() for x in geo[0]]
    for x in changed:x[:,1:]=0
    assert torch.equal(vision,img(changed)) and not torch.equal(vision,img.prior)
    net=SpatialBridge().eval()
    x=torch.randn(1,2496,1536)
    assert all(torch.equal(x,inject_target(x,a)) for a in net(*geo).values())
    net.load_state_dict(load_file(WEIGHTS/'blocks.safetensors'))
    blocks=net(*geo)
    other=net(changed,*geo[1:])
    assert sorted(blocks)==[5,15,25]
    for i,a in blocks.items():
        assert a.shape==(1,1248,1536) and torch.isfinite(a).all() and a.abs().max()<=.35
        assert torch.equal(a[:,:416],other[i][:,:416]) and not torch.equal(a[:,416:],other[i][:,416:])
        y=inject_target(x,a)
        assert torch.equal(x[:,1248:],y[:,1248:]) and not torch.equal(x[:,:1248],y[:,:1248])
    print('PASS first-frame isolation, three nonzero target-only residuals, zero-init identity')


def check():
    data=dataset()
    by_id={r['id']:r for r in data}
    assert len(by_id)==len(data)==139
    vision,tr,stats,cfg=[load(k) for k in ['vision','train','metrics','eval/config']]
    assert vision['sha256']==tr['vision']==cfg['vision']==sha(WEIGHTS/'vision.safetensors')
    assert tr['sha256']==cfg['blocks']==sha(WEIGHTS/'blocks.safetensors')
    assert tr['geo']==cfg['geo']==sha(V1) and tr['manifest']==sha(MID/'pairs.json')
    assert tr['best']==min(tr['trace'][1:],key=lambda r:r['mean']) and tr['zero_max_abs']==0
    assert vision['best']==min(vision['trace'],key=lambda r:r['mse'])
    assert (len(vision['train']),len(vision['val']),len(tr['train']),len(tr['val']))==(112,14,56,4)
    for job in [vision,tr]:
        for split in ['train','val']:
            assert len(set(job[split]))==len(job[split]) and all(by_id[i]['split']==split for i in job[split])
    assert Counter(by_id[k]['domain'] for k in tr['train'])=={'sim':40,'road':16}
    assert [s['id'] for s in tr['steps']]==tr['train']
    assert [s['step'] for s in tr['steps']]==list(range(1,57))
    assert all(s['grad']>0 and np.isfinite([s['grad'],s['mse'],*s['rms']]).all() for s in tr['steps'])
    print('PASS split isolation, training progress and weight digests')
    bridges()
    assert len(stats['rows'])==13 and {r['id'] for r in stats['rows']}=={r['id'] for r in data if r['split']=='test'}
    for row in stats['rows']:
        name=row['id']
        meta=load('eval/'+name)
        assert meta['vision']==cfg['vision'] and meta['blocks']==cfg['blocks']
        s=read(MID/'pairs'/(name+'.pt'))
        for key,field in [('src','source_sha256'),('target','target_sha256')]:
            assert hashlib.sha256(s[key].numpy().tobytes()).hexdigest()==by_id[name][field]
        assert np.allclose(s['src_pose'].numpy()@DELTA,s['tgt_pose'].numpy())
        if name in ('city','sim_000'):
            assert meta['public_api_exact'] and max(meta['v1_replay_mae'].values())==0
        assert min(row['effect'].values())>0
        with np.load(OUT/'eval'/(name+'.npz')) as raw:
            for k in KEYS:
                pred=raw[k]
                error=np.abs(pred.astype('int16')-s['target'].numpy())
                if row['domain']=='road':error=error[s['z_target'].isfinite().numpy()]
                assert abs(error.mean()-row['scores'][k]['mae'])<.001
    for key in KEYS:
        for domain in ['sim','road']:
            values=[r['scores'][key]['mae'] for r in stats['rows'] if r['domain']==domain]
            assert np.isclose(np.mean(values),stats['stats'][domain]['mean'][key]['mae'])
    fresh=read(OUT/'fresh.pt')
    assert fresh['meta']['group'] not in {r['group'] for r in data}
    assert set(fresh)==set('meta src src_pose tgt_pose uv z_target time taps'.split())
    assert np.allclose(fresh['src_pose'].numpy()@DELTA,fresh['tgt_pose'].numpy())
    assert not stats['fresh']['clip_loaded'] and not stats['fresh']['t5_loaded']
    assert np.load(OUT/'fresh.npy').shape==(81,256,416,3)
    print('PASS 104 raw predictions, public API parity, original replay, 81-frame source only')
    for name in ['fresh','fresh_compare','city_compare','highway_compare','night_compare','sim_000_compare']:
        cap=cv2.VideoCapture(str(MEDIA/(name+'.mp4')))
        n,fps=(81,20) if name.startswith('fresh') else (9,5)
        assert abs(cap.get(cv2.CAP_PROP_FPS)-fps)<.01
        for _ in range(n):
            ok,frame=cap.read()
            assert ok and frame.std()>1
        assert not cap.read()[0]
        cap.release()
    assert '__METRICS__' not in (OUT/'index.html').read_text()
    print('PASS six complete MP4s, HTML and metrics')


if __name__=='__main__':check()

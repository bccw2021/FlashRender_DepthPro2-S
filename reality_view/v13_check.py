"""Offline integrity checks for V13 training, paired measurements and previews."""
from collections import Counter
import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from camera import offset
from v12_vision import read,dataset,OUT as OLD
from v13_pairs import OUT,load,source,sha_rgb,VIEWS
from v13_model import MotionAdapter
from v13_evaluate import check_links,variants


def check_inputs():
    rows=load('pairs')
    assert len({r['id'] for r in rows})==len(rows)==82
    assert Counter(r['split'] for r in rows)==dict(train=48,val=6,test=28)
    groups={}
    sources={}
    for r in rows:
        for key,d in [('group',groups),('source_sha256',sources)]:
            assert d.setdefault(r[key],r['split'])==r['split']
    old={r['source_sha256'] for r in dataset()}
    for group in sorted({r['group'] for r in rows if 'view' in r}):
        part=[r for r in rows if r['group']==group]
        assert {r['view'] for r in part}==set(VIEWS) and len({r['source_sha256'] for r in part})==1
        assert part[0]['source_sha256'] not in old and len({r['target_sha256'] for r in part})==5
        for r in part:
            d=source(r)
            assert sha_rgb(d['src'].numpy())==r['source_sha256']
            assert sha_rgb(d['target'].numpy())==r['target_sha256']
            assert not (d['visible']&d['hidden']).any() and d['hidden'].any()
            assert np.allclose(d['src_pose'].numpy()@offset(*VIEWS[r['view']]),d['tgt_pose'].numpy())
    print('PASS 12 new scenes, five views each, 48/6/28 split, no leakage by scene or source hash')
    return rows


@torch.no_grad()
def check_network():
    d=source(next(r for r in load('pairs') if r['id']=='cam09_low'))
    taps=d['taps'].float().unsqueeze(1).unbind()
    inputs=[taps,d['uv'][None],d['z_target'][None],torch.tensor([[[-1.,0.]]]).expand(1,9,2)]
    net=MotionAdapter()
    assert all(not a.count_nonzero() for a in net(*inputs)[0].values())
    net.load_state_dict(load_file(OUT/'weights/motion.safetensors'))
    normal,_=net(*inputs)
    still,_=net(*inputs,static=True)
    wrong,_=net(*inputs,shift=True)
    changed,_=net(*inputs[:3],-inputs[3])
    for i,a in normal.items():
        assert a.isfinite().all() and a.shape==(1,1248,1536)
        assert torch.equal(a[:,:416],still[i][:,:416])
        assert all(not torch.equal(a,x[i]) for x in (still,wrong,changed))
    print('PASS zero initialization, causal first group, temporal, spatial and camera sensitivity')


def verify():
    rows=check_inputs()
    names={r['id']:r for r in rows}
    check_network()
    cfg=check_links()
    stats=load('metrics')
    assert cfg==load('eval/config')==stats['fresh']['config']
    for key,n in [('train',48),('distill',24)]:
        state=load(key)
        assert [r['step'] for r in state['steps']]==list(range(1,n+1))
        assert [r['id'] for r in state['steps']]==state['train']
        assert all(names[k]['split']=='train' for k in state['train'])
        assert all(names[k]['split']=='val' for k in state['val'])
        assert min(state['trace'][1:],key=lambda v:v['score'])['step']==state['best']['step']
        assert all(np.isfinite(x['grad']) and x['grad']>0 for x in state['steps'])
    assert sum(x['meanflow'] is not None for x in load('distill')['steps'])==8
    assert {r['id'] for r in stats['rows']}=={r['id'] for r in rows if r['split']=='test'}
    total=0
    for row in stats['rows']:
        name=row['id']
        r=names[name]
        d=source(r)
        if 'view' not in r:
            assert load('eval/'+name)['replay_bf16_mae']==0
        with np.load(OUT/'eval'/(name+'.npz')) as f:
            assert set(f.files)==set(variants(r))
            for k in f.files:
                arr=f[k]
                y=d['target'].numpy()
                valid=d['z_target'].isfinite().numpy() if r['domain']=='road' else np.ones(y.shape[:3],bool)
                err=arr.astype('int16')-y
                metrics=row['scores'][k]
                assert abs(metrics['mae']-np.abs(err[valid]).mean())<.001
                assert abs(metrics['delta_mae']-np.abs(np.diff(err,axis=0)[valid[:-1]&valid[1:]]).mean())<.001
                if 'view' in r:
                    assert abs(metrics['occluded']-np.abs(err[d['hidden'].numpy()]).mean())<.001
                total+=1
    assert total==124
    print('PASS 48 training steps, 24 distillation steps, 8 MeanFlow auxiliary steps, 124 results and original replay')
    fresh=stats['fresh']
    assert fresh['group'] not in {r['group'] for r in dataset()+rows}
    assert fresh['frames']==81 and not fresh['clip_loaded'] and not fresh['t5_loaded']
    for mode in ['cold','warm']:
        assert len(fresh['chunks'][mode]['overlap_mae'])==9
    for k in ('v13','student','warm','cold'):
        a=np.load(OUT/('fresh_'+k+'.npy'))
        assert a.shape==(81,256,416,3) and sha_rgb(a)=={**fresh['full'],**fresh['chunks']}[k]['digest']
    for key in ('city','city_views','sim_000','cam09_mid','fresh_compare','window_compare','fresh_v13','fresh_student','fresh_cold','fresh_warm'):
        n,fps=(9,5) if key in ('city','city_views','sim_000','cam09_mid') else (81,20)
        cap=cv2.VideoCapture(str(OUT/'media'/(key+'.mp4')))
        assert abs(cap.get(cv2.CAP_PROP_FPS)-fps)<.01
        for _ in range(n):
            ok,frame=cap.read()
            assert ok and frame.std()>1
        assert not cap.read()[0]
        cap.release()
    assert '__DATA__' not in (OUT/'index.html').read_text()
    print('PASS 10 videos, 81-frame trip, warm/cold windows and HTML')


if __name__=='__main__':verify()

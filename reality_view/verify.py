"""Consistency checks for the local experiment. Does not assess view fidelity."""
import json
from pathlib import Path
import cv2
import numpy as np
from camera import OUT, H, W, N, VIEWS, offset


def verify_video(filename, n, width, height):
    cap = cv2.VideoCapture(str(filename))
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-20) < .01
    for i in range(n):
        ok, frame = cap.read()
        assert ok and frame.shape == (height,width,3), (filename,i)
    assert not cap.read()[0]
    cap.release()


for scene in ['city', 'highway', 'night']:
    folder = OUT / scene
    z = np.load(folder/'z_m.npy', mmap_mode='r')
    assert z.shape == (N,H,W) and (z>0).all() and np.isfinite(z).mean()>.1
    for key, values in json.loads((folder/'mesh.json').read_text()).items():
        assert len(values)==N and all(0<v<=1 for v in values)
    for key in ('mid','roof'):
        for frame in (0,40,80):
            with np.load(folder / f'mesh_{key}_{frame}.npz') as m:
                assert np.array_equal(m['mask'], np.isfinite(m['z_target']))
                assert np.isfinite(m['uv'][m['mask']]).all()
    print(scene, 'depth and UV passed')

folder = OUT/'city'
for key in ['mid_4nfe','roof_4nfe','mid_1nfe','mid_4nfe_t0_n9','mid_1nfe_t0_n9','mid_4nfe_t72_n9']:
    r=json.loads((folder/f'flash_{key}.json').read_text())
    n=r['frames']
    with np.load(folder/f'flash_{key}.npz') as d:
        assert d['traj'].shape == d['traj_cond'].shape == (1,n,19)
        assert np.allclose(d['rel_poses'].reshape(n,3,4), offset(*VIEWS[r['view']])[:3])
        assert np.allclose(d['traj_cond'][0,0,7:].reshape(3,4),np.eye(4)[:3])
        assert np.max(abs(d['seconds']-(np.arange(n)+r.get('start',0))/20))<.025
    verify_video(folder/f'flash_{key}.mp4',n,W,H)
    verify_video(folder/f'compare_{key}.mp4',n,1248,720)
    gap=json.loads((folder/f'compare_{key}.json').read_text())
    assert len(gap['rgb_mae'])==n and np.isfinite(gap['rgb_mae']).all()
    print(key, n, round(r['seconds'],2), round(gap['mean_mae'],2))

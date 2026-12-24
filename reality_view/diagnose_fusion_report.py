"""Report native-resolution matched renderings. No sharpening or RGB compositing."""
import json
import numpy as np
import cv2
from mid_report import encode_mp4,measure
from mid_reference import match
from v12_vision import read,MID,ROOT

DEST=ROOT/'fusion_diagnosis'
TITLES={'base':'FlashRender / high camera','off':'V13 / input residual 0%',
        'q25':'V13 / input residual 25%','q50':'V13 / input residual 50%',
        'q75':'V13 / input residual 75%','full':'V13 / input residual 100%',
        'restore':'V13 / restore CLIP','src':'Source camera','target':'Target camera'}


def labeled(rgb,text):
    band=np.empty((len(rgb),32,rgb.shape[2],3),np.uint8)
    band[:]=(14,34,47)
    for x in band:cv2.putText(x,text,(10,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(222,248,239),1,cv2.LINE_AA)
    return np.concatenate([band,rgb],axis=1)


def run():
    metadata=json.loads((DEST/'run.json').read_text())
    scenes={}
    for name in metadata['cases']:
        with np.load(DEST/(name+'.npz')) as d:
            x={k:d[k] for k in d.files}
        s=read(MID/'pairs'/(name+'.pt'))
        target=s['target'].numpy()
        valid=s['z_target'].isfinite().numpy()
        sim=name.startswith('sim_')
        scores={}
        for key,a in x.items():
            m=measure(a,target,np.ones_like(valid) if sim else valid)
            m['laplacian_variance']=float(np.mean([cv2.Laplacian(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),cv2.CV_32F).var() for im in a]))
            if sim:m.update(match(np.load(MID/'templates'/(name+'.npy')),a))
            scores[key]=m
        scenes[name]=scores
        x.update(src=s['src'].numpy(),target=target)
        def line(keys):
            return np.concatenate([labeled(x[k],'Warp / partial proxy' if k=='target' and not sim else TITLES[k]) for k in keys],2)
        grid=np.concatenate([line(['src','base','target']),line(['off','q50','full']),line(['q25','q75','restore'])],1)
        encode_mp4(DEST/(name+'.mp4'),grid,5)
        assert cv2.imwrite(str(DEST/(name+'.png')),grid[4,:,:,::-1])
        if name=='city':
            trip=line(['base','q50','full'])
            assert cv2.imwrite(str(DEST/'comparison.png'),trip[4,:,:,::-1])
            encode_mp4(DEST/'comparison.mp4',trip,5)
    road=['city','night','highway']
    means={k:{f:float(np.mean([scenes[n][k][f] for n in road])) for f in scenes['city'][k]} for k in scenes['city']}
    (DEST/'metrics.json').write_text(json.dumps(dict(road=means,scenes=scenes),indent=2,allow_nan=False))
    for split in [means,scenes['sim_000']]:
        for k,m in split.items():
            print(k,{a:round(m[a],4) for a in ['mae','edge_f1','edge_recall','edge_precision','laplacian_variance','height_fixed_pitch','angle','height'] if a in m})


if __name__=='__main__':run()

"""Create offline comparison, measurements and captioned inspection reels."""
import argparse
import base64
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from skimage.metrics import structural_similarity
from mid_reference import match
from mid_data import DIR

cv2.setNumThreads(2)


def measure(rgb, target, mask):
    diff=rgb.astype('float32')-target.astype('float32')
    err=diff[mask]
    ssim=[]
    hits_rgb=hits_ref=count_rgb=count_ref=0
    neighborhood = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    def contour(im,valid):
        return (cv2.Canny(cv2.GaussianBlur(im,(3,3),.8),40,100,L2gradient=True)>0) & valid
    for f,t,m in zip(rgb,target,mask):
        f8,t8=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in [f,t]]
        _,s=structural_similarity(f8,t8,data_range=255,full=True)
        valid=cv2.erode(m.astype('uint8'),np.ones((7,7),'uint8'),
                        borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        assert valid.any()
        ssim.append(float(s[valid].mean()))
        e, ref=contour(f8,valid),contour(t8,valid)
        count_rgb+=int(e.sum())
        count_ref+=int(ref.sum())
        hits_rgb+=int(cv2.dilate(ref.astype('uint8'),neighborhood)[e].sum())
        hits_ref+=int(cv2.dilate(e.astype('uint8'),neighborhood)[ref].sum())
    precision=hits_rgb/max(count_rgb,1)
    recall=hits_ref/max(count_ref,1)
    both=mask[1:]&mask[:-1]
    motion=np.diff(diff,axis=0)[both]
    return dict(mae=float(np.abs(err).mean()),psnr=float(10*np.log10(255**2/np.mean(err**2))),
                ssim=float(np.mean(ssim)),delta_mae=float(np.abs(motion).mean()),
                support=float(mask.mean()),edge_recall=recall,edge_precision=precision,
                edge_f1=2*precision*recall/max(precision+recall,1e-8))


def encode_mp4(path,frames,fps):
    h,w=frames.shape[1:3]
    subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-f','rawvideo','-s',f'{w}x{h}',
                    '-pix_fmt','rgb24','-r',str(fps),'-i','pipe:0','-c:v','libx264','-crf','14',
                    '-threads','3','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],
                   input=frames.tobytes(),check=True)


def inspection(a,name,domain,step):
    def frame(rgb,label):
        strip=np.full((rgb.shape[0]//12,rgb.shape[1],3),[18,42,48],dtype=np.uint8)
        cv2.putText(strip,label,(7,strip.shape[0]*7//10),cv2.FONT_HERSHEY_SIMPLEX,rgb.shape[1]/950,
                    (225,243,233),max(1,rgb.shape[1]//530),cv2.LINE_AA)
        return np.vstack((strip,rgb))
    label="Paired target / simulator" if domain=="sim" else "Depth warp / partial proxy"
    result=[]
    for i in range(len(a['base'])):
        top=np.hstack([frame(a['source'][i],f"{name}   /   input   /   t={i/20:.2f}s"),
                       frame(a['target'][i],label)])
        bot=np.hstack([frame(a['base'][i],"FlashRender / generated / baseline"),
                       frame(a['adapted'][i],f"Generated / GeometryAdapter / step {step}")])
        result.append(np.vstack([top,bot]))
    rgb=np.stack(result)
    return rgb[:,:rgb.shape[1]//2*2]


def url(im):
    ok,buf=cv2.imencode('.webp',im[:,:,::-1],[cv2.IMWRITE_WEBP_QUALITY,90])
    assert ok
    return 'data:image/webp;base64,'+base64.b64encode(buf).decode('ascii')


def summary(items):
    return {key:float(np.mean([row[key] for row in items]))
            for key in items[0] if isinstance(items[0][key],(int,float)) and items[0][key] is not None}


def compose(source, uv, valid, prediction):
    """Source RGB reprojection on supported pixels. Never read target RGB."""
    width = source.shape[2]
    blend = []
    for rgb, grid, support, raw in zip(source, uv, valid, prediction):
        warped = cv2.remap(rgb, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        distance = cv2.distanceTransform(support.astype('uint8'), cv2.DIST_L2, 5)
        alpha = np.clip(distance / (width / 104), 0., 1.)[..., None]
        mixed = np.rint(alpha * warped + (1. - alpha) * raw).astype('uint8')
        assert np.array_equal(mixed[~support], raw[~support])
        blend.append(mixed)
    return np.stack(blend)


def extra(a, sourcefile, media, name, images):
    sample = torch.load(sourcefile, mmap=True, weights_only=True, map_location='cpu')
    assert np.array_equal(sample['src'].numpy(), a['source'])
    assert np.array_equal(np.isfinite(sample['z_target'].numpy()), a['valid'])
    combined = compose(a['source'], sample['uv'].numpy(), a['valid'], a['adapted'])
    images['combined'] = [url(frame) for frame in combined]
    encode_mp4(media/(name+'_combined.mp4'), combined, 20)
    return combined


def make(root):
    ev=root/'eval'
    cfg=json.loads((ev/'config.json').read_text())
    assert cfg['checkpoint_sha256']==hashlib.sha256((root/'best.pt').read_bytes()).hexdigest()
    ck = torch.load(root/'best.pt',map_location='cpu',weights_only=True)
    assert ck['step']==cfg['step'] and ck['manifest']==hashlib.sha256((DIR/'pairs.json').read_bytes()).hexdigest()
    save_file(ck['adapter'],root/'geometry_adapter.safetensors',
              metadata={'base':cfg['base'],'step':str(cfg['step']),'manifest':ck['manifest'],
                        'encoder':'DepthPro2-S','view':'up 1.5 m, down 10 deg'})
    rows,all_frames,lookup,composite=[],{},{},{}
    media=root/'media'
    media.mkdir(exist_ok=True)
    scenes=json.loads((DIR/'pairs.json').read_text())
    clips={'sim':[], 'road':[]}
    for rec in scenes:
        if rec['split']!='test':
            continue
        name,domain=rec['id'],rec['domain']
        assert rec['height_m']==1.5 and rec['pitch_deg']==10
        path=ev/(name+'.npz')
        with np.load(path) as raw:
            a=dict(raw)
        assert hashlib.sha256(a['source'].tobytes()).hexdigest()==rec['source_sha256']
        assert hashlib.sha256(a['target'].tobytes()).hexdigest()==rec['target_sha256']
        clip=inspection(a,name,domain,cfg['step'])
        clips[domain].append(clip)
        encode_mp4(media/(name+'.mp4'),clip,4)
        encode_mp4(media/(name+'_raw.mp4'),a['adapted'],20)
        all_frames[name]={k:[url(f) for f in frames] for k,frames in a.items() if k!='valid'}
        merged=extra(a,DIR/'pairs'/(name+'.pt'),media,name,all_frames[name])
        lookup[name]={}
        mask=np.ones_like(a['valid']) if domain=='sim' else a['valid']
        if domain=='sim':
            templates=np.load(DIR/'templates'/(name+'.npy'))
            stats=measure(merged,a['target'],mask)
            stats.update(match(templates,merged))
            stats['height_abs_err']=abs(stats['height']-1.5)
            stats['pitch_abs_err']=abs(stats['angle']-10)
            composite[name]=stats
        for variant in ['base','adapted','shifted']:
            pred=a[variant]
            stats=measure(pred,a['target'],mask)
            if domain=='sim':
                stats.update(match(templates,pred))
                stats['unknown_mae']=float(np.abs(pred.astype('float32')-a['target'])[~a['valid']].mean())
                stats['height_abs_err']=abs(stats['height']-1.5)
                stats['pitch_abs_err']=abs(stats['angle']-10)
            lookup[name][variant]=stats
            rows.append(dict(id=name,domain=domain,variant=variant,**stats))
    for domain,videos in clips.items():
        encode_mp4(media/(domain+'_reel.mp4'),np.concatenate(videos),4)
    totals={}
    for domain in ['sim','road']:
        totals[domain]={v:summary([r for r in rows if r['domain']==domain and r['variant']==v])
                        for v in ['base','adapted','shifted']}
    full={}
    folder=root/'full'
    if (folder/'city.npz').exists():
        info=json.loads((folder/'city.json').read_text())
        assert cfg['checkpoint_sha256']==info['sha256']
        with np.load(folder/'city.npz') as raw:
            a=dict(raw)
        encode_mp4(media/'city832.mp4',inspection(a,'city832','road',cfg['step']),4)
        all_frames['city832']={k:[url(f) for f in frames] for k,frames in a.items() if k!='valid'}
        fused=extra(a,DIR/'city_832.pt',media,'city832',all_frames['city832'])
        panels = [cv2.resize(im[4],(416,240),interpolation=cv2.INTER_AREA)
                  for im in [a['source'], a['adapted'], fused]]
        assert cv2.imwrite(str(media/'city_comparison.jpg'),np.hstack(panels)[:,:,::-1],
                           [cv2.IMWRITE_JPEG_QUALITY,96])
        full={v:measure(a[v],a['target'],a['valid']) for v in ['base','adapted']}
        lookup['city832']=full
    history=[json.loads(line) for line in (root/'history.jsonl').read_text().splitlines()]
    assert len(rows)==39 and len(clips['road'])==3 and len(clips['sim'])==10
    with (root/'metrics.csv').open('w',newline='') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report=dict(config=cfg,summary=totals,metrics=lookup,history=history,full=full,
                combined=dict(sim=summary(list(composite.values())),per_scene=composite))
    payload=json.dumps(report,ensure_ascii=False,allow_nan=False)
    (root/'metrics.json').write_text(payload)
    print(json.dumps(totals,indent=2))
    print('full',full)
    template=Path(__file__).with_name('mid.html').read_text()
    doc=template.replace('@@STATS@@',payload).replace('@@IMAGES@@',json.dumps(all_frames))
    (root/'index.html').write_text(doc)
    print('Wrote',root/'index.html')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='mid_v1')
    make(DIR/p.parse_args().run)

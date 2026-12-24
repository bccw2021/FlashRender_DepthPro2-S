"""Compare the actual decoded releases. No ground-truth video at the requested viewpoint."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from camera import N, H, W
from original_depth import digest, key
from mid_report import measure

cv2.setNumThreads(2)


def decode(path, size=(W,H)):
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == 20, path
    frames = []
    try:
        for _ in range(N):
            ok, bgr = cap.read()
            assert ok and bgr.shape == (size[1],size[0],3), path
            frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        assert not cap.read()[0], path
    finally:
        cap.release()
    return np.stack(frames)


def band(text, side, accent):
    a = Image.new('RGB',(W,52),'#102432')
    draw = ImageDraw.Draw(a)
    draw.rectangle((0,0,6,51),fill=accent)
    fonts = '/usr/share/fonts/opentype/noto/NotoSansCJK-'
    bold = ImageFont.truetype(fonts+'Bold.ttc',22,index=2)
    regular = ImageFont.truetype(fonts+'Regular.ttc',18,index=2)
    draw.text((21,24),text,font=bold,fill='#f6fbff',anchor='lm')
    draw.text((W-17,24),side,font=regular,fill=accent,anchor='rm')
    return np.array(a)


def encode(path, frames, grid, names):
    side = '随车  +1.5 m  /  下俯 10°' if path.parent.name=='high' else '原版轨迹  /  cam_type 1'
    bars = {k:band(names[k], 'comma2k19   /   20 fps' if k=='source' else side,
                   '#99b0c2' if k=='source' else '#a7caff' if k=='original' else '#71e5c8') for row in grid for k in row}
    w, h = W*len(grid[0]), (H+52)*len(grid)
    args = ['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-s',f'{w}x{h}',
            '-pix_fmt','rgb24','-r','20','-i','pipe:0','-an','-c:v','libx264','-crf','14',
            '-threads','4','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as enc:
        for i in range(N):
            canvas = np.vstack([np.hstack([np.vstack([bars[k],frames[k][i]]) for k in row]) for row in grid])
            if i in [0,40,80]:
                Image.fromarray(canvas).save(path.with_name(f'{path.stem}_{i:02d}.jpg'),quality=96,subsampling=0)
            enc.stdin.write(canvas.tobytes())
        enc.stdin.close()
        assert enc.wait() == 0
    check = decode(path,(w,h))
    assert check.shape == (N,h,w,3)
    return dict(width=w,height=h,sha256=digest(path))


def signal(clip):
    gray = [cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in clip]
    sharp = [float(cv2.Laplacian(x,cv2.CV_32F).var()) for x in gray]
    changes = [float(cv2.absdiff(a,b).mean()) for a,b in zip(clip,clip[1:])]
    return dict(low_contrast_frames=sum(int(x.std()<5) for x in gray),
                laplacian_variance=float(np.mean(sharp)), mean_adjacent_change=float(np.mean(changes)))


def compare(out,view,strengths):
    folder = out/view
    assert len(strengths)>=2 and strengths[0]==0 and len(strengths)==len(set(strengths))
    meta = json.loads((out/'input.json').read_text())
    geo = json.loads((folder/'geometry.json').read_text())
    assert meta['rgb_sha256']==digest(out/'source.npy')
    frames = {'source':np.load(out/'source.npy',mmap_mode='r')}
    names = {'source':'输入视频','original':'原版 FlashRender'}
    stats = {}
    for a in strengths:
        name=key(a)
        path=folder/(name+'.mp4')
        run=json.loads(path.with_suffix('.json').read_text())
        assert all(run[k]==v for k,v in meta.items())
        assert (run['alpha'],run['view'],run['seed'],run['nfe'],run['mode']) == (a/100,view,0,4,'any')
        assert digest(path)==run['sha256']
        if a:
            assert digest(folder/'geometry.json')==run['geometry_sha256']
            names[name]=f'FlashRender + DepthPro2-S    {a}%'
        frames[name]=decode(path)
        g=frames[name]
        stats[name]=dict(**signal(g),change_from_original=float(cv2.absdiff(
            g.reshape(-1,W,3),frames['original'].reshape(-1,W,3)).mean()))
        if a:
            assert stats[name]['change_from_original']>0
    if view=='high':
        uv = np.load(folder/'uv.npy',mmap_mode='r')
        valid = np.load(folder/'valid.npy',mmap_mode='r')
        assert valid.shape==(N,H,W) and np.isclose(valid.mean(),geo['coverage'])
        warped = np.stack([cv2.remap(rgb,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                           for rgb,grid in zip(frames['source'],uv)])
        for name, stat in stats.items():
            stat['proxy']=measure(frames[name], warped, valid)
    report=dict(view=view, frames=N, fps=20, coverage=geo['coverage'],
                reference='Masked reprojection of the input using the same predicted depth, no real target.'
                          if view=='high' else 'Changes from the native original only. No target score.',
                metrics=stats)
    print(json.dumps(report,indent=2,allow_nan=False), flush=True)
    reports={}
    if len(strengths)==3:
        grid=[['source','original'],[key(strengths[1]),key(strengths[2])]]
        reports['comparison']=encode(folder/'comparison.mp4',frames,grid,names)
    for a in strengths[1:]:
        tag='ab_'+str(a)
        reports[tag]=encode(folder/(tag+'.mp4'),frames,[['original',key(a)]],names)
    report['media']=reports
    (folder/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Decoded full comparison videos', reports)



def page(out):
    high,cam = [json.loads((out/view/'summary.json').read_text()) for view in ('high','cam1')]
    html = Path(__file__).with_name('original_depth.html').read_text()
    videos = []
    for clip,title in [('cam1/ab_50','原版转向对照'), ('high/comparison','高位四路对照'),
                       ('high/ab_50','高位半强度'), ('high/ab_100','高位完整强度')]:
        view,name=clip.split('/')
        info = (cam if view=='cam1' else high)['media'][name]
        file = out / (clip+'.mp4')
        assert digest(file)==info['sha256']
        fallback=file.with_suffix('.webm')
        if not fallback.exists() or fallback.stat().st_mtime < file.stat().st_mtime:
            subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-y','-i',str(file),
                            '-c:v','libvpx-vp9','-threads','4','-row-mt','1','-deadline','realtime',
                            '-cpu-used','6','-crf','25','-b:v','0','-pix_fmt','yuv420p',str(fallback)],check=True)
        videos.append(f'<video {"hidden" if videos else ""} controls loop muted playsinline preload="metadata" '
                      f'aria-label="{title}" poster="{clip}_00.jpg"><source type="video/mp4" src="{clip}.mp4">'
                      f'<source type="video/webm" src="{clip}.webm"></video>')
    rows=[]
    for name,title in [('original','原版'), ('depth_50','DepthPro2-S 50%'), ('depth_100','DepthPro2-S 100%')]:
        p=high['metrics'][name]['proxy']
        rows.append(f'<tr><td>{title}</td><td>{p["mae"]:.2f}</td><td>{p["delta_mae"]:.2f}</td>'
                    f'<td>{p["edge_recall"]:.1%}</td><td>{p["edge_f1"]:.3f}</td></tr>')
    for k,v in dict(videos=''.join(videos),rows=''.join(rows),high=f"{high['coverage']:.1%}",
                    cam=f"{cam['coverage']:.1%}").items():
        html=html.replace('@@'+k+'@@',v)
    assert '@@' not in html
    (out/'index.html').write_text(html)
    print('Report',out/'index.html')


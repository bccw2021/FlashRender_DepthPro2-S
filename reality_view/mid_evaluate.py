"""Held-out four-step FlashRender retakes with fixed noise and optional UVE control."""
import hashlib
import json
import zipfile

import numpy as np
import torch

from mid_cache import DIR, STAGE, read_sample
from mid_model import H, W, T, conditions, load_model, loss_fn, records, rollout


def complete(dest, rec):
    name = rec['id']
    try:
        meta = json.loads((dest/f'{name}.json').read_text())
        with np.load(dest/f'{name}.npz') as f:
            for k in ('base', 'adapted', 'shifted', 'source', 'target'):
                im = f[k]
                if im.shape != (T,H,W,3) or im.dtype != np.uint8:
                    return False
                if k in ('source', 'target') and hashlib.sha256(im.tobytes()).hexdigest() != rec[k+'_sha256']:
                    return False
            return meta['id'] == name and f['valid'].shape == (T,H,W)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


@torch.no_grad()
def evaluate(args):
    root=DIR/args.run
    dest=root/'eval'
    dest.mkdir(parents=True,exist_ok=True)
    path=root/'best.pt'
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    assert ckpt['manifest']==hashlib.sha256((DIR/'pairs.json').read_bytes()).hexdigest()
    pipe=load_model(decoder=True)
    adapter=pipe.dit.geometry_adapter.eval()
    adapter.load_state_dict(ckpt['adapter'],strict=True)
    print('Loaded best',ckpt['step'],ckpt['best'])
    details=dict(step=ckpt['step'],seed=0,base=STAGE,steps=4,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    config = dest/'config.json'
    if args.resume and json.loads(config.read_text()) != details:
        raise ValueError('Checkpoint or settings changed. Re-run evaluate without --resume.')
    config.write_text(json.dumps(details,indent=2))
    # Only the original source, pose, UV and inferred depth are used during rollout.
    for rec in records():
        if rec['split']!='test':
            continue
        name=rec['id']
        if args.resume and complete(dest,rec):
            print('Reusing verified output', name, flush=True)
            continue
        control,geo,goal,weights=conditions(pipe,rec)
        residual=adapter(*geo)
        # Shift source patch features by half the grid, keeping the geometry fixed.
        wrong=adapter([torch.roll(t,shifts=13,dims=3) for t in geo[0]],*geo[1:])
        assert residual.shape==(1,1248,1536) and residual.isfinite().all()
        assert not torch.equal(wrong,residual)
        images={}
        losses={}
        for label,a in [('base',None),('adapted',residual),('shifted',wrong)]:
            z=rollout(pipe,control,a,0)
            assert torch.isfinite(z).all()
            losses[label]=float(loss_fn(z,goal,weights))
            decoded=pipe.vae.decode(z,device='cuda',tiled=False)
            assert decoded.isfinite().all()
            frames=np.stack([np.asarray(img) for img in pipe.vae_output_to_video(decoded)])
            assert frames.shape==(T,H,W,3)
            images[label]=frames
        src=read_sample(rec)
        np.savez_compressed(dest/f'{name}.npz',source=src['src'].numpy(),target=src['target'].numpy(),
                            valid=src['z_target'].isfinite().numpy(),**images)
        result=dict(id=name,domain=rec['domain'],latent_mse=losses,
                    residual_rms=float(residual.square().mean().sqrt()),
                    shift_effect=float((residual-wrong).square().mean().sqrt()))
        print(result,flush=True)
        (dest/f'{name}.json').write_text(json.dumps(result,indent=2))
    print('Evaluation complete',flush=True)


"""Cache the four-step teacher for training and the V2 comparison only."""
import hashlib
import json
import time
import torch
import numpy as np
from safetensors.torch import load_file
from v2_priors import prior,WEIGHTS,load_model
from v2_model import full_video
from v2_infer import decoder
from v3_data import ROOT,V2


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    records=json.loads((ROOT/'cross.json').read_text())
    ref=V2/'runs/holes/render.safetensors'
    digest=[hashlib.sha256(f.read_bytes()).hexdigest() for f in [WEIGHTS,ref]]
    pipe=None
    for r in records[32:64]+records[:16]:
        cache=ROOT/'priors'/(r['id']+'.pt')
        if cache.exists():
            prev=torch.load(cache,map_location='cpu',weights_only=True)
            if prev['meta']==r and prev['digest']==digest:continue
        if pipe is None:
            pipe=load_model(live=True)
            adapter=pipe.dit.geometry_adapter
            adapter.load_state_dict(load_file(WEIGHTS))
            adapter.eval().requires_grad_(False)
            net=decoder(ref)
        d=torch.load(ROOT/'cross'/(r['id']+'.pt'),weights_only=True,mmap=True)
        assert d['meta']==r
        started=time.monotonic()
        raw=prior(pipe,d,r['K'],9)
        old=full_video(net,d,r['K'],9,raw)
        seconds=time.monotonic()-started
        assert raw.shape==d['src'].shape
        torch.save(dict(meta=r,digest=digest,raw=raw,v2=torch.from_numpy(old['v2']),
                        seconds=seconds),cache.with_suffix('.part'))
        cache.with_suffix('.part').replace(cache)
        print(r['id'],r['split'],round(seconds,3),flush=True)
    print('complete')


if __name__=='__main__':main()

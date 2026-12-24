"""Check numerical equivalence of CUDA readout and quantify the stability tradeoff."""
import json
import numpy as np
import torch
from v6_common import ROOT,read,dataset
from v6_engine import prepare,inputs,Scene,models,byte
from v6_diagnose import score
from v6_train import validate
from safetensors import safe_open


@torch.inference_mode()
def main():
    nets=models()
    val=dataset('val')
    validation=validate(nets,val)
    with safe_open(ROOT/'weights/layer.safetensors',framework='np') as f:
        assert abs(validation['score']-float(f.metadata()['score']))<.0001,validation
    print('training validation',validation)
    rows=[]
    worst=0.
    for r in val:
        d=read(r)
        state=Scene()
        valid=[]
        clips={'plain':[],'stable':[]}
        for i in range(r['frames']):
            p,_=prepare(nets,inputs(d,slice(i,i+1)),r['K'],state)
            pred,_,_,raw=nets[-1].stream(p,state)
            if i==4:
                ref=nets[-1](p)[0]
                diff=(ref-raw).abs().max().item()
                assert diff<.001,(r['id'],diff)
                worst=max(worst,diff)
            for k,v in [('plain',raw),('stable',pred)]:clips[k].append(byte(v)[0].numpy())
            valid.append(p[3][0,0].cpu().numpy())
        valid=np.stack(valid)
        body=d['target_instances'].numpy()>0
        rows.append({key:score(np.stack(v),d['target'].numpy(),~valid,body,valid) for key,v in clips.items()})
    summary={k:{f:float(np.mean([r[k][f] for r in rows if r[k][f]!=None])) for f in ('hole','body','dt')} for k in clips}
    print('max difference',worst,summary)
    (ROOT/'validation.json').write_text(json.dumps(dict(aggregate=summary,worst=worst,validation=validation,rows=rows),indent=2))


if __name__=='__main__':main()

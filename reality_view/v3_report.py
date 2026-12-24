"""Build local HTML and per-clip CSV without web services or external scripts."""
import csv
import json
from pathlib import Path
from v3_model import ROOT


def build():
    data={k:json.loads((ROOT/(k+'.json')).read_text()) for k in ('metrics','media','benchmark','checks')}
    rows=data['metrics']['rows']
    flat=[]
    for name,row in rows.items():
        for method,values in (row['methods'] or {'v2':{},'distill':{}}).items():
            flat.append(dict(clip=name,group=row['group'],frames=row['frames'],method=method,
                             support=row['coverage'],history_fraction=row['hist'],
                             frame_change=row.get(method+'_change'),**values))
    with (ROOT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in flat for k in r)))
        w.writeheader()
        w.writerows(flat)
    data['validation']={}
    for stage in ('warm','control','distill'):
        records=[json.loads(line) for line in (ROOT/'student'/(stage+'.jsonl')).read_text().splitlines()]
        data['validation'][stage]=[dict(step=r['step'],**r['val']) for r in records if 'val' in r]
    html=Path(__file__).with_name('v3.html').read_text()
    (ROOT/'index.html').write_text(html.replace('/*EXPERIMENT*/',json.dumps(data,allow_nan=False)))
    print(ROOT/'index.html')


if __name__=='__main__':build()


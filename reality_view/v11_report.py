"""Self-contained data for offline scene and ablation inspection."""
import hashlib
from v11_common import *


if __name__=='__main__':
    data={k:load(k) for k in ('media','panels','metrics','checks','sustained')}
    data['metrics']['high']={k:v for k,v in data['metrics'].pop('rows').items() if k.startswith('high_')}
    data['trajectory']=load('trajectory')['groups']
    data['labels']=load('labels')['summary']
    det=load('detection')
    data.update(detection=det['groups'],perlog=det['logs'])
    data['thresholds']=load('settings')['chosen']
    for k,w in data['checks']['weights'].items():
        assert hashlib.sha256((WEIGHTS/(k+'.safetensors')).read_bytes()).hexdigest()==w['sha256']
    template=Path(__file__).with_name('v11.html').read_text()
    content=template.replace('/*RESULTS*/',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    (ROOT/'index.html').write_text(content)
    print(ROOT/'index.html')

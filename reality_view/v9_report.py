"""Embed tables and metadata so the viewer can run over file://."""
from v9_common import *
import hashlib


if __name__=='__main__':
    data={k:load(k) for k in ('metrics','media','panels','checks','benchmark','sustained','overlap')}
    del data['metrics']['rows']
    data['detection']=load('detection')['groups']
    data['labels']=load('labels')['summary']
    data['identity']=load('identity')['groups']
    for k,w in data['checks']['weights'].items():
        assert hashlib.sha256((WEIGHTS/(k+'.safetensors')).read_bytes()).hexdigest()==w['sha256']
    template=Path(__file__).with_name('v9.html').read_text()
    content=template.replace('/*RESULTS*/',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    (ROOT/'index.html').write_text(content)
    print(ROOT/'index.html')

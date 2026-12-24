"""Bundle report data for offline file access."""
from v8_common import *
import hashlib

if __name__=='__main__':
    data={k:load(k) for k in ('metrics','high','checks','benchmark','depth','audit','media','panels')}
    del data['metrics']['rows'],data['benchmark']['digests']
    for k,w in data['checks']['weights'].items():
        assert hashlib.sha256((WEIGHTS/(k+'.safetensors')).read_bytes()).hexdigest()==w['sha256']
    template=Path(__file__).with_name('v8.html').read_text()
    content=template.replace('/*RESULTS*/',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    (ROOT/'index.html').write_text(content)
    print(ROOT/'index.html')

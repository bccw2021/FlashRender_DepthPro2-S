"""Embed numeric results and an offline media index, with no file:// fetch."""
from v7_common import *
import re
import hashlib


def main():
    doc={key:load(key) for key in ('checks','benchmark','metrics','high','media')}
    del doc['metrics']['rows'],doc['benchmark']['digests']
    for name,rec in doc['checks']['training'].items():
        assert hashlib.sha256((ROOT/'weights'/(name+'.safetensors')).read_bytes()).hexdigest()==rec['sha256']
    source=Path(__file__).with_name('v7.html').read_text()
    content=source.replace('/*RESULTS*/',json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    for url in re.findall(r'href="([^"]+)"',content.split('<script>')[0]):
        if not url.startswith('#'):assert (ROOT/url).is_file(),url
    (ROOT/'index.html').write_text(content)
    print('complete',ROOT/'index.html')


if __name__=='__main__':main()

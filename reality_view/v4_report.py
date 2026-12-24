"""Render the local experiment viewer with embedded numeric results."""
from pathlib import Path
import json
from v4_network import ROOT

if __name__=='__main__':
    data={name:json.loads((ROOT/(name+'.json')).read_text())
          for name in ('metrics','independent','checks','benchmark','media')}
    template=Path(__file__).with_name('v4.html').read_text()
    (ROOT/'index.html').write_text(template.replace('/*EXPERIMENT*/',json.dumps(data,allow_nan=False)))
    print(ROOT/'index.html')

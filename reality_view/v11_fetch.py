"""Read-only anonymous AV2 sensor data. Fixed contiguous windows, no selection on labels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, requests, threading, time, xml.etree.ElementTree as ET
from v7_common import AV, ROOT as V7

ROOT=V7.parent/'mid_v11'
from v10_fetch import get,files,CAM


def manifest(pool):
    base='datasets/av2/sensor/val/'
    xml=ET.fromstring(get('',{'list-type':'2','prefix':base,'delimiter':'/','max-keys':32}))
    used={r['log'] for r in json.loads((V7.parent/'mid_v10/download.json').read_text())}|{AV.name}
    prefixes=[x.findtext('{*}Prefix') for x in xml.findall('{*}CommonPrefixes')]
    jobs=[dict(split='external',log=p.split('/')[-2],prefix=p) for p in prefixes if p.split('/')[-2] not in used][:4]
    assert len({r['log'] for r in jobs})==4
    inputs=[r['prefix']+'sensors/cameras/'+c+'/' for r in jobs for c in CAM]
    listings=list(pool.map(files,inputs))
    for i,r in enumerate(jobs):
        r['files']=[[k,None] for k in ['annotations.feather','city_SE3_egovehicle.feather','calibration/intrinsics.feather','calibration/egovehicle_SE3_sensor.feather']]
        for f in listings[i*3:i*3+3]:
            assert len(f)>=124 and all(k.startswith(r['prefix']) for k,m in f)
            r['files'].extend([[k[len(r['prefix']):],m] for k,m in sorted(f)[40:124]])
    return jobs


def download(row):
    r,(k,md5)=row
    path=ROOT/'raw'/r['log']/k
    assert path.resolve().is_relative_to((ROOT/'raw').resolve())
    if path.exists() and (not md5 or hashlib.md5(path.read_bytes()).hexdigest()==md5):return path.stat().st_size
    data=get(r['prefix']+k,md5=md5)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.with_suffix('.part').write_bytes(data)
    path.with_suffix('.part').replace(path)
    return len(data)


if __name__=='__main__':
    t=time.monotonic()
    index=ROOT/'download.json'
    with ThreadPoolExecutor(max_workers=14) as pool:
        jobs=json.loads(index.read_text()) if index.exists() else []
        if len(jobs)!=4:
            fresh=manifest(pool)
            assert jobs==fresh[:len(jobs)]
            jobs=fresh
        index.write_text(json.dumps(jobs,indent=2))
        for r in jobs:print(r['split'],r['log'],len(r['files']))
        mb=0
        for i,n in enumerate(pool.map(download,[(r,k) for r in jobs for k in r['files']]),1):
            mb+=n/1e6
            if i%64==0:print(i,round(mb,1),'MB',round(time.monotonic()-t,2),'s')
    print('complete',i)

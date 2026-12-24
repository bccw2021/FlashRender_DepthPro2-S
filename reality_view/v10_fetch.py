"""Read-only anonymous AV2 sensor data. Fixed contiguous windows, no selection on labels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, requests, threading, time, xml.etree.ElementTree as ET
from v7_common import AV, ROOT as V7

ROOT=V7.parent/'mid_v10'
BASE='https://argoverse.s3.us-east-1.amazonaws.com/'
CAM=['ring_front_center','ring_front_left','ring_front_right']
local=threading.local()


def get(key,params=None,md5=None):
    if not hasattr(local,'client'):
        local.client=requests.Session()
        local.client.trust_env=False
    for i in range(6):
        try:
            r=local.client.get(BASE+key,params=params,timeout=(7,25))
            r.raise_for_status()
            if md5:assert hashlib.md5(r.content).hexdigest()==md5
            return r.content
        except Exception as e:
            if i==5:raise
            if i>=2:print('retry',key,i,str(e)[:80])
            time.sleep(.3*2**i)


def files(prefix):
    xml=ET.fromstring(get('',{'list-type':'2','prefix':prefix}))
    assert xml.findtext('{*}IsTruncated')=='false'
    return [(x.findtext('{*}Key'),x.findtext('{*}ETag').strip('"')) for x in xml.findall('{*}Contents') if x.findtext('{*}Key').endswith('.jpg')]


def manifest(pool):
    jobs=[]
    for folder,count in [('train',6),('val',5)]:
        xml=ET.fromstring(get('',{'list-type':'2','prefix':f'datasets/av2/sensor/{folder}/','delimiter':'/','max-keys':count+2}))
        prefixes=[x.findtext('{*}Prefix') for x in xml.findall('{*}CommonPrefixes')]
        for j,pre in enumerate([p for p in prefixes if AV.name not in p][:count]):
            name=pre.split('/')[-2]
            split=('test' if j<2 else 'extra') if folder=='val' else ('dev' if j==5 else 'train')
            jobs.append(dict(split=split,log=name,prefix=pre))
    assert len({r['log'] for r in jobs})==11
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
        if len(jobs)!=11:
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

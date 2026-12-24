from v9_common import (ROOT as V9,V8,V7,V6,Rig,AV,W,H,load as load9,load8,old,jobs,
                       write,rigs,sensors,np,Path,json)

ROOT=V9.parent/'mid_v10'
WEIGHTS=ROOT/'weights'


def save(name,data):
    dst=ROOT/(name+'.json')
    tmp=dst.with_suffix('.partial')
    tmp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2))
    tmp.replace(dst)


def load(name):
    return json.loads((ROOT/(name+'.json')).read_text())


class Extra(Rig):
    def get(self,c,i):
        if c not in self.files:
            path=ROOT/'frames'/f'{self.name}_{c}'
            self.files[c]=[np.load(str(path)+s,mmap_mode='r') for s in ('_rgb.npy','_z.npy')]
        rgb,z=self.files[c]
        return np.array(rgb[i]),np.array(z[i],dtype=np.float32),self.k[c],self.poses[c][i]


def cameras():
    return {**{'av2':rigs()['av2']},**{m['name']:Extra(m) for m in load('rigs')}}


def targets(r):
    directory=V9 if r['rig']=='av2' else ROOT
    with np.load(directory/'labels'/(r['key']+'.npz')) as a:
        return a['ids'],a['boxes']

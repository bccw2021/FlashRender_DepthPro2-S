"""Generate a lateral-camera variant of the unchanged V6 simulator."""
from v7_common import ROOT
from pathlib import Path
import subprocess
source=Path(__file__).resolve().parent
code=['#define V4_LABELS','#include "streets.cpp"','static thread_local float sensor_x = 0.f;',
      'extern "C" void lateral(float x){sensor_x=x;}']
for name in ('avenue','crossing','v6_follow'):
    body=(source/(name+'.cpp')).read_text().replace('#include "streets.cpp"','')
    original='pitch,r(-.45,.45),speed*seconds'
    assert body.count(original)==1
    code.append(body.replace(original,'pitch,r(-.45,.45)+sensor_x,speed*seconds'))
path=ROOT/'rig.cpp'
path.write_text('\n'.join(code))
subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-I',str(source),str(path),'-o',str(ROOT/'rig.so')],check=True)

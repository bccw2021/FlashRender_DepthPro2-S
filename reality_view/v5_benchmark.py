"""Use the V4 timing boundaries, including host tracking and 3D map work."""
from v3_benchmark import run
from v5_demo import ROOT,Renderer
from v4_render import LAGS

if __name__=='__main__':run(Renderer.models(),Renderer,ROOT,max(LAGS))

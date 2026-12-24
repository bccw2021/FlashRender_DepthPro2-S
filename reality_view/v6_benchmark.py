"""Time with the same warm-up, depth, decoder and pose conventions as V5."""
from v3_benchmark import run
from v6_demo import ROOT,Renderer
from v4_render import LAGS

if __name__=='__main__':run(Renderer.models(),Renderer,ROOT,max(LAGS))

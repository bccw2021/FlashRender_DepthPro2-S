"""Match V3 timer boundaries, with raw depth computed independently for each trial."""
from v3_benchmark import run
from v4_demo import ROOT,Renderer
from v4_render import LAGS

if __name__=='__main__':run(Renderer.models(),Renderer,ROOT,max(LAGS))

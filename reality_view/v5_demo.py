"""Raw camera replay with one independent tracker and static world map per clip."""
from v3_demo import Stream,main
from v4_raster import parallel
from v5_engine import ROOT,Scene,models,candidates,INPUT_KEYS,byte


class Renderer(Stream):
    models=staticmethod(models)
    project=staticmethod(parallel)

    def __init__(self,depth,nets,k):
        super().__init__(depth,nets,k)
        self.state=Scene()
        self.history=self.state.observed

    def complete(self,inputs):
        d=dict(zip(INPUT_KEYS,inputs,strict=True))
        f,valid,_=candidates(self.net,d,self.k,self.state)
        return byte(self.net[2](f,valid))[0].numpy()


if __name__=='__main__':main(ROOT,Renderer)

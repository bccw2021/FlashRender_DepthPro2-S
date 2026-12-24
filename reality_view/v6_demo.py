"""Stream a calibrated single camera through the frozen V6 checkpoints."""
from v3_demo import Stream,main
from v4_raster import parallel
from v6_engine import ROOT,Scene,models,prepare,INPUT_KEYS,byte


class Renderer(Stream):
    models=staticmethod(models)
    project=staticmethod(parallel)

    def __init__(self,depth,nets,k):
        super().__init__(depth,nets,k)
        self.state=Scene()
        self.history=self.state.observed

    def complete(self,inputs):
        obs=dict(zip(INPUT_KEYS,inputs,strict=True))
        p,_=prepare(self.net,obs,self.k,self.state)
        return byte(self.net[-1].stream(p,self.state)[0])[0].numpy()


if __name__=='__main__':main(ROOT,Renderer)

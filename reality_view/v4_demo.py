"""Direct input video, calibrated intrinsics and source camera poses. No evaluation cache."""
from v4_raster import parallel
from v3_demo import Stream,main
from v4_render import ROOT,Memory,models,prepare,INPUT_KEYS,byte


class Renderer(Stream):
    models=staticmethod(models)
    project=staticmethod(parallel)

    def __init__(self,depth,nets,k):
        motion,detail=nets
        super().__init__(depth,detail,k)
        self.motion=motion
        self.state=Memory()
        self.history=self.state.observed

    def complete(self,inputs):
        d=dict(zip(INPUT_KEYS,inputs,strict=True))
        c=prepare(self.motion,d,self.k,state=self.state)
        return byte(self.net(c))[0].numpy()


if __name__=='__main__':main(ROOT,Renderer)

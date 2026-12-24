"""Research scaffold. No pretrained geometry-adapter weights are implied.

Frame tensors are [B,T,H,W,...]. Supply target-to-source UV from mesh.render.
The residual goes into target tokens only, immediately after dit.patchify.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def temporal_groups(x):
    b, t, h, w, d = x.shape
    if (t-1) % 4:
        raise ValueError("Wan Video VAE requires T = 4k + 1")
    return torch.cat([x[:, :1], x[:, 1:].reshape(b, (t-1)//4, 4, h, w, d).mean(2)], dim=1)


def project_to_target(x, uv, z_target):
    """Sample projected features and append coverage and inverse depth per patch."""
    b,t,h,w = z_target.shape
    ph,pw = h//16,w//16
    mask = torch.isfinite(z_target) & (z_target > 0) & torch.isfinite(uv).all(-1)
    valid = mask.reshape(b*t,1,h,w).float()
    grid = (uv.float() + .5) * uv.new_tensor([2/w,2/h], dtype=torch.float32) - 1
    grid = grid.reshape(b*t,h,w,2).permute(0,3,1,2)
    grid = torch.where(valid.bool(), grid, 0.)
    # A cheap approximation: sample at the valid UV centroid per 16x16 cell.
    hits = F.avg_pool2d(valid,16)
    grid = F.avg_pool2d(grid,16) / hits.clamp_min(1e-6)
    warped = F.grid_sample(x.float(), grid.permute(0,2,3,1), align_corners=False,
                           padding_mode='border') * hits
    inv = torch.where(mask, 1./z_target.float().clamp_min(.5), 0.)
    inv = F.avg_pool2d(inv.reshape(b*t,1,h,w),16)
    tokens = torch.cat([warped, hits, inv],dim=1).permute(0,2,3,1).reshape(b,t,ph,pw,-1)
    return tokens


class GeometryAdapter(nn.Module):
    def __init__(self, hidden=128, dim=1536):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(4))
        self.project = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, hidden), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(hidden+2, hidden), nn.SiLU())
        self.out = nn.Linear(hidden, dim, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, taps, uv, z_target):
        """Four [B,T,H/16,W/16,384] taps, UV pixel indices, Z in meters or inf."""
        b, t, h, w = z_target.shape
        if len(taps) != 4 or h % 16 or w % 16 or uv.shape != (b,t,h,w,2):
            raise ValueError("Inconsistent UV, depth or feature dimensions")
        ph, pw = h//16, w//16
        if not all(x.shape == (b,t,ph,pw,384) for x in taps):
            raise ValueError("Taps must align with 16-pixel patches")
        features = sum(a*f for a, f in zip(self.weights.softmax(0), taps))
        x = self.project(features).reshape(b*t, ph, pw, -1).permute(0,3,1,2)
        tokens = project_to_target(x, uv, z_target)
        pooled = temporal_groups(tokens)
        out = self.out(self.fuse(pooled.to(x.dtype)))
        return out.flatten(1,3)


def inject_target(x, residual):
    target, source = x.chunk(2,dim=1)
    if target.shape != residual.shape or source.shape != target.shape:
        raise ValueError("Expected two equal token streams, with target first")
    return torch.cat([target + residual.to(target), source], dim=1)


if __name__ == "__main__":
    import numpy as np
    from camera import OUT
    torch.manual_seed(3)
    path = OUT / 'city'
    x = torch.load(path/'features_040.pt', map_location='cpu', weights_only=True)
    taps = [x[f'block_{b}'][None,None] for b in (2,5,8,11)]
    with np.load(path/'mesh_mid_40.npz') as d:
        uv, z = [torch.from_numpy(d[k])[None,None] for k in ('uv','z_target')]
    adapter = GeometryAdapter()
    a = adapter(taps, uv, z)
    assert a.shape == (1,1560,1536) and torch.isfinite(a).all() and a.count_nonzero()==0
    joint = torch.randn(1,3120,1536)
    assert torch.equal(inject_target(joint, a), joint)
    a.mean().backward()
    assert 0 < adapter.out.weight.grad.norm() < float('inf')
    with torch.no_grad():
        adapter.out.weight.copy_(adapter.out.weight.grad)
        b = inject_target(joint, adapter(taps, uv, z))
        assert torch.equal(b[:,1560:], joint[:,1560:]) and not torch.equal(b[:,:1560], joint[:,:1560])
    for n in (9,81):
        t = torch.arange(n).reshape(1,n,1,1,1).float()
        groups = temporal_groups(t).flatten()
        assert len(groups)==(n-1)//4+1 and groups[0]==0 and groups[1]==2.5 and groups[-1]==n-2.5
    print("PASS: real feature + UV, identity, finite output gradient, target only, T=9/81",
          sum(t.numel() for t in adapter.parameters()), "parameters")

"""Fail closed unless the S12 rasterizer reproduces the official zero-gradient output."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings as OfficialSettings,
    GaussianRasterizer as OfficialRasterizer,
)

ROOT = Path(__file__).resolve().parent
FORK = ROOT / "renderer" / "diff_gaussian_rasterization"
spec = importlib.util.spec_from_file_location(
    "s12_raster", FORK / "__init__.py", submodule_search_locations=[str(FORK)]
)
shaded = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = shaded
spec.loader.exec_module(shaded)


def settings(cls, device):
    fov = 0.8
    p = torch.zeros((4, 4), device=device)
    p[0, 0] = p[1, 1] = 1 / torch.tan(torch.tensor(fov / 2, device=device))
    p[2, 2] = 100 / (100 - .01)
    p[2, 3] = 1
    p[3, 2] = -100 * .01 / (100 - .01)
    return cls(
        image_height=96, image_width=96, tanfovx=float(torch.tan(torch.tensor(fov / 2))),
        tanfovy=float(torch.tan(torch.tensor(fov / 2))), bg=torch.zeros(3, device=device),
        scale_modifier=1., viewmatrix=torch.eye(4, device=device), projmatrix=p,
        sh_degree=3, campos=torch.zeros(3, device=device), prefiltered=False,
        debug=False, antialiasing=False,
    )


def main():
    torch.manual_seed(20261229)
    device = "cuda"
    n = 31
    xyz = torch.randn(n, 3, device=device) * .25
    xyz[:, 2] += 2.5
    sh = torch.randn(n, 16, 3, device=device) * .1
    scales = torch.full((n, 3), .08, device=device)
    rotations = torch.zeros(n, 4, device=device)
    rotations[:, 0] = 1
    opacity = torch.full((n, 1), .65, device=device)
    means2d = torch.zeros_like(xyz)
    kw = dict(means3D=xyz, means2D=means2d, opacities=opacity,
              shs=sh, scales=scales, rotations=rotations)
    official = OfficialRasterizer(settings(OfficialSettings, device))(**kw)[0]
    fork = shaded.GaussianRasterizer(settings(shaded.GaussianRasterizationSettings, device))
    zero = torch.zeros(n, 3, 2, device=device)
    plain = fork(**kw)[0]
    flat = fork(**kw, screen_gradients=zero)[0]
    gradient = zero.clone()
    gradient[:, 0, 0] = .015
    tinted = fork(**kw, screen_gradients=gradient)[0]
    torch.cuda.synchronize()
    result = dict(
        official_vs_fork_max_abs=float((official - plain).abs().max()),
        official_vs_zero_max_abs=float((official - flat).abs().max()),
        shaded_vs_zero_max_abs=float((tinted - flat).abs().max()),
        finite=bool(torch.isfinite(tinted).all()),
    )
    assert torch.equal(official, plain), result
    assert torch.equal(official, flat), result
    assert result["finite"] and result["shaded_vs_zero_max_abs"] > 0, result
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

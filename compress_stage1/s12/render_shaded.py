"""Official 3DGS rasterization with per-pixel SH-DC spatial colour.

The S12 CUDA fork changes only the colour lookup in the forward compositing
kernel. Geometry, opacity, ordering, SH degree 1-3, and image clamp remain the
official implementation. Spatial colour is clamped per splat and pixel.
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from utils.general_utils import build_rotation

HERE = Path(__file__).resolve().parent
FORK = HERE / "renderer" / "diff_gaussian_rasterization"
spec = importlib.util.spec_from_file_location(
    "s12_raster", FORK / "__init__.py", submodule_search_locations=[str(FORK)]
)
shaded = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = shaded
spec.loader.exec_module(shaded)
SH_C0 = 0.28209479177387814


def screen_gradient(pc, camera, local, chunk=100_000):
    """Conditional 3D Gaussian mean at each screen pixel, linearized at mu."""
    xyz = pc.get_xyz
    if local.shape != (len(xyz), 3, 2):
        raise ValueError(f"Gradient shape {local.shape} does not match {len(xyz)} splats")
    out = torch.empty((len(xyz), 3, 2), device=xyz.device, dtype=torch.float32)
    if not np.any(local):
        return torch.zeros((len(xyz), 3, 2), device=xyz.device, dtype=torch.float32)
    view = camera.world_view_transform
    axes = view[:3, :3]
    fx = camera.image_width / (2 * math.tan(camera.FoVx / 2))
    fy = camera.image_height / (2 * math.tan(camera.FoVy / 2))
    eye = torch.eye(2, device=xyz.device, dtype=torch.float64)
    for lo in range(0, len(xyz), chunk):
        hi = min(lo + chunk, len(xyz))
        x = xyz[lo:hi]
        rot = build_rotation(pc.get_rotation[lo:hi])
        scale = pc.get_scaling[lo:hi]
        covariance = (rot * scale.square()[:, None, :]) @ rot.transpose(1, 2)
        world_gradient = (torch.as_tensor(local[lo:hi].copy(), device=x.device) @
                          rot[:, :, :2].transpose(1, 2))
        cam = x @ axes + view[3, :3]
        z = cam[:, 2].clamp_min(1e-4)
        jx = fx / z[:, None] * (axes[:, 0] - (cam[:, 0] / z)[:, None] * axes[:, 2])
        jy = fy / z[:, None] * (axes[:, 1] - (cam[:, 1] / z)[:, None] * axes[:, 2])
        jacobian = torch.stack((jx, jy), dim=1).double()
        cov3j = covariance.double() @ jacobian.transpose(1, 2)
        cov2 = jacobian @ cov3j
        ridge = 1e-5 * cov2.diagonal(dim1=1, dim2=2).sum(1).clamp_min(0) + 1e-8
        cov2 = cov2 + ridge[:, None, None] * eye
        rhs = (world_gradient.double() @ cov3j).transpose(1, 2)
        valid = (cam[:, 2] > 1e-4) & torch.isfinite(cov2).all((1, 2)) & torch.isfinite(rhs).all((1, 2))
        cov2 = torch.where(valid[:, None, None], cov2, eye)
        rhs = torch.where(valid[:, None, None], rhs, 0.)
        out[lo:hi] = (torch.linalg.solve(cov2, rhs).transpose(1, 2) * SH_C0).float()
    if not torch.isfinite(out).all():
        raise FloatingPointError("Nonfinite projected gradient")
    return out.contiguous()


@torch.no_grad()
def render(camera, pc, pipe, background, gradient_local):
    raster_settings = shaded.GaussianRasterizationSettings(
        image_height=int(camera.image_height), image_width=int(camera.image_width),
        tanfovx=math.tan(camera.FoVx / 2), tanfovy=math.tan(camera.FoVy / 2),
        bg=background, scale_modifier=1.,
        viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform,
        sh_degree=pc.active_sh_degree, campos=camera.camera_center,
        prefiltered=False, debug=pipe.debug, antialiasing=pipe.antialiasing,
    )
    rasterizer = shaded.GaussianRasterizer(raster_settings=raster_settings)
    gradient = screen_gradient(pc, camera, gradient_local)
    image, radii, depth = rasterizer(
        means3D=pc.get_xyz, means2D=torch.zeros_like(pc.get_xyz),
        shs=pc.get_features, opacities=pc.get_opacity,
        scales=pc.get_scaling, rotations=pc.get_rotation,
        screen_gradients=gradient,
    )
    return image.clamp(0, 1)

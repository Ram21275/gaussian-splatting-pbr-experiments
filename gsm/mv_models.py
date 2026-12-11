"""Loaders for ImageDream and IDArb with unmodified upstream source.

ImageDream's mv_unet.py imports `xformers` and `kiui.cam`. Neither works here (xformers is not installed;
kiui fails to import on Python 3.13), so this module registers minimal shims first:
- xformers.ops.memory_efficient_attention(q,k,v,attn_bias,op) -> plain scaled dot-product attention, same formula;
- kiui.cam.orbit_camera -> copied formula from kiuikit (opengl look-at, y-up).
"""
import os, sys, types
import numpy as np
import torch
import torch.nn.functional as F

TP = "/media/kavinder/hdd2/RAM/gaussian-splatting/third_party"
ID_REPO, IM_REPO = "lizb6626/IDArb", "ashawkey/imagedream-ipmv-diffusers"


def _install_shims():
    if "xformers" not in sys.modules:
        xf = types.ModuleType("xformers"); ops = types.ModuleType("xformers.ops")
        def mea(q, k, v, attn_bias=None, op=None):
            return F.scaled_dot_product_attention(q, k, v)
        ops.memory_efficient_attention = mea; xf.ops = ops
        sys.modules["xformers"] = xf; sys.modules["xformers.ops"] = ops
    if "kiui.cam" not in sys.modules:
        def norm(x): return x / np.linalg.norm(x)
        def orbit_camera(elevation, azimuth, radius=1, is_degree=True, target=None, opengl=True):
            if is_degree: elevation, azimuth = np.deg2rad(elevation), np.deg2rad(azimuth)
            campos = np.array([radius * np.cos(elevation) * np.sin(azimuth), -radius * np.sin(elevation),
                               radius * np.cos(elevation) * np.cos(azimuth)])
            assert target is None and opengl
            fwd = norm(campos); right = norm(np.cross(np.array([0, 1, 0], dtype=np.float32), fwd)); up = norm(np.cross(fwd, right))
            T = np.eye(4, dtype=np.float32); T[:3, :3] = np.stack([right, up, fwd], axis=1); T[:3, 3] = campos
            return T
        k = types.ModuleType("kiui"); c = types.ModuleType("kiui.cam"); c.orbit_camera = orbit_camera; k.cam = c
        sys.modules["kiui"] = k; sys.modules["kiui.cam"] = c


def load_imagedream(dev, dtype=torch.float16):
    _install_shims()
    from huggingface_hub import snapshot_download
    from diffusers import AutoencoderKL, DDIMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer, CLIPVisionModel, CLIPImageProcessor
    root = snapshot_download(IM_REPO, local_files_only=True)
    sys.path.insert(0, f"{TP}/imagedream_src/unet")
    from mv_unet import MultiViewUNetModel, get_camera
    unet = MultiViewUNetModel.from_pretrained(root, subfolder="unet", torch_dtype=dtype).to(dev).eval()
    vae = AutoencoderKL.from_pretrained(root, subfolder="vae", torch_dtype=dtype).to(dev).eval()
    te = CLIPTextModel.from_pretrained(root, subfolder="text_encoder", torch_dtype=dtype).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained(root, subfolder="tokenizer")
    ie = CLIPVisionModel.from_pretrained(root, subfolder="image_encoder", torch_dtype=dtype).to(dev).eval()
    fe = CLIPImageProcessor.from_pretrained(root, subfolder="feature_extractor")
    sch = DDIMScheduler.from_pretrained(root, subfolder="scheduler")
    return dict(unet=unet, vae=vae, text_encoder=te, tokenizer=tok, image_encoder=ie, feature_extractor=fe,
                scheduler=sch, get_camera=get_camera)


def load_idarb(dev, dtype=torch.float16):
    sys.path.insert(0, f"{TP}/IDArb")
    from huggingface_hub import snapshot_download
    from diffusers import AutoencoderKL, DDIMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer
    from idarbdiffusion.models.unet_dr2d_condition import UNetDR2DConditionModel
    root = snapshot_download(ID_REPO, local_files_only=True)
    unet = UNetDR2DConditionModel.from_pretrained(root, subfolder="unet", torch_dtype=dtype).to(dev).eval()
    vae = AutoencoderKL.from_pretrained(root, subfolder="vae", torch_dtype=dtype).to(dev).eval()
    te = CLIPTextModel.from_pretrained(root, subfolder="text_encoder", torch_dtype=dtype).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained(root, subfolder="tokenizer")
    sch = DDIMScheduler.from_pretrained(root, subfolder="scheduler")
    ids = tok(["albedo", "normal", "metallic and roughness"], max_length=tok.model_max_length, padding="max_length",
              truncation=True, return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        task_emb = te(ids, return_dict=False)[0]
    del te
    return dict(unet=unet, vae=vae, scheduler=sch, task_emb=task_emb)


def idarb_pose(az_deg, el_deg, dist):
    """Upstream custom_mv_dataset.get_pose: [theta from +z, azimuth, normalised log radius, 0]; radius clipped to [1.2, 2.2]."""
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    x, y, z = dist * np.cos(el) * np.cos(az), dist * np.cos(el) * np.sin(az), dist * np.sin(el)
    theta = np.arctan2(np.sqrt(x * x + y * y), z); azim = np.arctan2(y, x)
    r = np.clip(np.sqrt(x * x + y * y + z * z), 1.2, 2.2)
    return torch.tensor([theta, azim, (np.log(r) - np.log(1.2)) / (np.log(2.2) - np.log(1.2)) * np.pi, 0.0], dtype=torch.float32)

"""Experiment 0B-MV extraction: ImageDream and IDArb features on the same 4-view 256 px white-background renders.
See experiments/meeting/EXP0B_MV_PLAN.md. Hooks: ImageDream output_blocks[5,8]; IDArb up_blocks[1,2].
  python -m gsm.exp0bmv_extract --split val [--limit N] [--bs 4]
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from .scene import make_object, render_gt, MV_CAMS, CAM_DIST
from .exp0_extract import objects, pool_target, GRID
from .mv_models import load_imagedream, load_idarb, idarb_pose

OUT = "data/exp0mv"
RES = 256
T_FEAT = 150
IDARB_STEPS = 20
SEED = 0
LAYERS = ["up1", "up2"]
DOMAINS = ["albedo", "normal", "mro"]


def pool(x):
    return F.adaptive_avg_pool2d(x.float(), GRID).half().cpu()


class Capture:
    def __init__(self, blocks):
        self.acts, self.on = {}, True
        def mk(name):
            def f(mod, inp, out):
                if self.on:
                    self.acts[name] = pool(out[0] if isinstance(out, tuple) else out)
            return f
        self.h = [b.register_forward_hook(mk(n)) for n, b in blocks.items()]


@torch.no_grad()
def imagedream_feats(m, cap, x, gen, dev):
    """x (B,4,3,H,W) in [0,1]. Reference frame = view 0 (azimuth 0); its features are discarded."""
    B, V = x.shape[:2]; dt = next(m["unet"].parameters()).dtype
    lat = m["vae"].encode(x.reshape(B * V, 3, RES, RES).to(dev, dt) * 2 - 1).latent_dist.mean * m["vae"].config.scaling_factor
    noise = torch.randn(lat.shape, generator=gen, device=dev, dtype=lat.dtype)
    t = torch.full((len(lat),), T_FEAT, device=dev, dtype=torch.long)
    noisy = m["scheduler"].add_noise(lat, noise, t).reshape(B, V, *lat.shape[1:])
    ref = lat.reshape(B, V, *lat.shape[1:])[:, 0]
    frames = torch.cat([noisy, ref[:, None]], 1).reshape(B * (V + 1), *lat.shape[1:])
    refs_u8 = (x[:, 0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    px = m["feature_extractor"]([r for r in refs_u8], return_tensors="pt").pixel_values.to(dev, dt)
    ip = m["image_encoder"](px, output_hidden_states=True).hidden_states[-2].repeat_interleave(V + 1, dim=0)
    ids = m["tokenizer"]("", padding="max_length", max_length=m["tokenizer"].model_max_length, truncation=True, return_tensors="pt").input_ids.to(dev)
    ctx = m["text_encoder"](ids)[0].to(dt).expand(B * (V + 1), -1, -1)
    cam = m["get_camera"](V, elevation=5, extra_view=True).to(dev, dt).repeat(B, 1)
    ts = torch.full((B * (V + 1),), float(T_FEAT), device=dev, dtype=dt)
    m["unet"](frames, ts, ctx, camera=cam, num_frames=V + 1, ip=ip, ip_img=ref)
    keep = torch.tensor([i for i in range(B * (V + 1)) if i % (V + 1) != V])
    return {k: v[keep].reshape(B, V, *v.shape[1:]) for k, v in cap.acts.items()}


@torch.no_grad()
def idarb_feats(m, cap, x, pose, gen, dev):
    """x (B,4,3,H,W) in [0,1]. DDIM sampling; features captured at the step nearest T_FEAT. Returns feats and decoded maps."""
    B, V = x.shape[:2]; Nd = len(DOMAINS); dt = next(m["unet"].parameters()).dtype
    sf = m["vae"].config.scaling_factor
    il = m["vae"].encode(x.reshape(B * V, 3, RES, RES).to(dev, dt) * 2 - 1).latent_dist.mode() * sf
    il = il.repeat_interleave(Nd, dim=0)
    txt = m["task_emb"].to(dt)[torch.arange(Nd, device=dev).repeat(B * V)]
    sch = m["scheduler"]; sch.set_timesteps(IDARB_STEPS, device=dev)
    pick = int((sch.timesteps - T_FEAT).abs().argmin()); t_used = int(sch.timesteps[pick])
    lat = torch.randn(B * V * Nd, 4, RES // 8, RES // 8, generator=gen, device=dev, dtype=dt) * sch.init_noise_sigma
    p = pose.to(dev, dt)[None].expand(B, -1, -1)
    for i, t in enumerate(sch.timesteps):
        cap.on = i == pick
        inp = sch.scale_model_input(torch.cat([lat, il], 1), t)
        out = m["unet"](inp, t, encoder_hidden_states=txt, num_views=V, pose=p, class_labels=None).sample
        lat = sch.step(out, t, lat, eta=0.0).prev_sample
    cap.on = True
    im = []
    for s in range(0, len(lat), 12):
        im.append(m["vae"].decode(lat[s:s + 12] / sf, return_dict=False)[0])
    im = ((torch.cat(im).float() + 1) / 2).clamp(0, 1)
    im = F.interpolate(im, size=128, mode="area").permute(0, 2, 3, 1).half().cpu().reshape(B, V, Nd, 128, 128, 3)
    feats = {}
    for k, v in cap.acts.items():
        v = v.reshape(B, V, Nd, *v.shape[1:])
        for d, name in enumerate(DOMAINS):
            feats[(name, k)] = v[:, :, d]
    return feats, im, t_used


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True); ap.add_argument("--limit", type=int)
    ap.add_argument("--bs", type=int, default=4); a = ap.parse_args()
    dev = "cuda"; os.makedirs(OUT, exist_ok=True); t0 = time.time()
    objs = objects(a.split)[: a.limit]; n = len(objs)
    ID = load_imagedream(dev); AR = load_idarb(dev)
    capI = Capture({"up1": ID["unet"].output_blocks[5], "up2": ID["unet"].output_blocks[8]})
    capA = Capture({"up1": AR["unet"].up_blocks[1], "up2": AR["unet"].up_blocks[2]})
    pose = torch.stack([idarb_pose(az, el, CAM_DIST) for az, el in MV_CAMS])
    T = {k: [] for k in ["mask", "normal_world", "depth", "albedo", "rough", "metal", "part", "matid"]}
    Fu = {k: [] for k in ["mask", "normal_world", "depth", "albedo", "rough", "metal", "rgb"]}
    F_ = {("imagedream", l): [] for l in LAYERS}; F_.update({(d, l): [] for d in DOMAINS for l in LAYERS})
    preds, used = [], set(); genI = torch.Generator(device=dev).manual_seed(SEED); genA = torch.Generator(device=dev).manual_seed(SEED + 1)
    ds = lambda x: F.interpolate(x.permute(0, 3, 1, 2).float(), size=128, mode="area").permute(0, 2, 3, 1).half().cpu()
    for s in range(0, n, a.bs):
        chunk = objs[s:s + a.bs]; xs = []
        for (sh, m, r) in chunk:
            g = render_gt(make_object(sh, m, r), MV_CAMS, dev, res=RES, lights=["L0_train"])
            for k_, v_ in g.items():
                if not torch.isfinite(v_).all(): raise FloatingPointError(f"non-finite GT {k_} {(sh, m, r)}")
            xs.append((g["rgb_L0_train"] + (1 - g["mask"])).clamp(0, 1))    # white background, sRGB
            T["mask"].append(pool_target(g["mask"]).cpu()); T["normal_world"].append(pool_target(g["normal"]).cpu())
            for k in ["depth", "albedo", "rough", "metal"]: T[k].append(pool_target(g[k]).cpu())
            T["part"].append(pool_target(g["part"], "mode").cpu()); T["matid"].append(pool_target(g["matid"], "mode").cpu())
            Fu["mask"].append(ds(g["mask"])); Fu["normal_world"].append(ds(g["normal"])); Fu["rgb"].append(ds(xs[-1]))
            for k in ["depth", "albedo", "rough", "metal"]: Fu[k].append(ds(g[k]))
        x = torch.stack(xs).permute(0, 1, 4, 2, 3)
        fi = imagedream_feats(ID, capI, x, genI, dev)
        for l in LAYERS: F_[("imagedream", l)].append(fi[l])
        fa, im, t_used = idarb_feats(AR, capA, x, pose, genA, dev); used.add(t_used)
        for k, v in fa.items(): F_[k].append(v)
        preds.append(im)
        if s % (a.bs * 10) == 0: print(f"[{a.split}] {s + len(chunk)}/{n} {time.time() - t0:.0f}s", flush=True)
    feats = {}
    for (name, l), v in F_.items():
        feats.setdefault(name, {})[l] = torch.cat(v)
    rec = dict(objects=objs, split=a.split, protocol="P3-white-mv", res=RES, grid=GRID, t_feat=T_FEAT, idarb_steps=IDARB_STEPS,
               idarb_t_used=sorted(used), targets={k: torch.stack(v) for k, v in T.items()},
               full128={k: torch.stack(v) for k, v in Fu.items()}, feats=feats, preds_idarb=torch.cat(preds), seconds=time.time() - t0)
    p = f"{OUT}/{a.split}{'' if a.limit is None else f'_lim{a.limit}'}.pt"; torch.save(rec, p)
    print(json.dumps(dict(path=p, n=n, t_used=sorted(used), seconds=rec["seconds"], shapes={k: list(v["up2"].shape) for k, v in feats.items()})))


if __name__ == "__main__":
    main()

"""Stage-I depth and normal priors for GAINS on Synthetic4Relight (the 8 selected views only).

Writes depth_npy/{name}_depth.npy (H,W in [0,1]) and normals_npy/{name}_normals.npy (3,H,W, camera space).
GAINS does not publish its exact Marigold settings. Assumptions here: v1-1 checkpoints, default steps,
no ensembling, input = sRGB-encoded EXR with its background left in.
"""
import argparse, json, os, time
import numpy as np, torch, OpenEXR
from PIL import Image
from diffusers import MarigoldDepthPipeline, MarigoldNormalsPipeline

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--scenes", nargs="+", required=True)
a = ap.parse_args()
srgb = lambda x: np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-6, None) ** (1 / 2.4) - .055).clip(0, 1)

def selected(scene, n=8, start=20, span=70):           # same index rule as scene/dataset_readers.py
    fr = json.load(open(f"{scene}/transforms_train.json"))["frames"][start:start + span]
    return [fr[round(i * (len(fr) - 1) / (n - 1))]["file_path"] for i in range(n)]

def load(p):
    c = OpenEXR.File(p).channels(); e = (c["RGB"] if "RGB" in c else c["RGBA"]).pixels[..., :3].astype(np.float32)
    return Image.fromarray((srgb(e) * 255).round().astype(np.uint8))

t0 = time.time()
for kind, cls, ck in [("depth", MarigoldDepthPipeline, "prs-eth/marigold-depth-v1-1"), ("normals", MarigoldNormalsPipeline, "prs-eth/marigold-normals-v1-1")]:
    pipe = cls.from_pretrained(ck, torch_dtype=torch.float16, variant="fp16").to("cuda"); pipe.set_progress_bar_config(disable=True)
    for s in a.scenes:
        out = f"{a.root}/{s}/{kind}_npy"; os.makedirs(out, exist_ok=True)
        for f in selected(f"{a.root}/{s}"):
            name = os.path.basename(f) + "_rgb"
            p = pipe(load(f"{a.root}/{s}/{f}_rgb.exr"), generator=torch.Generator("cuda").manual_seed(0)).prediction[0]
            arr = p[..., 0] if kind == "depth" else p.transpose(2, 0, 1)
            assert np.isfinite(arr).all()
            np.save(f"{out}/{name}_{kind}.npy", arr.astype(np.float32))
        print(s, kind, arr.shape, float(arr.min()), float(arr.max()), flush=True)
    del pipe; torch.cuda.empty_cache()
print(f"done in {time.time()-t0:.0f}s, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB")

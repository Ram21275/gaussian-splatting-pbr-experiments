"""Held-out image quality for official (A) and spatially shaded (B, C) models."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ["S1"])
import s1
from fused_ssim import fused_ssim
from lpipsPyTorch.modules.lpips import LPIPS
from render_shaded import render as shaded_render
from rollout import sha


def load_gradient(directory, ply, count):
    with np.load(directory / "shading_v1.npz", allow_pickle=False) as data:
        if int(data["version"][0]) != 1 or str(data["ply_sha256"]) != sha(ply):
            raise ValueError(f"Sidecar PLY hash/version mismatch: {directory}")
        gradient = data["gradient"]
    if gradient.shape != (count, 3, 2) or gradient.dtype != np.float32 or not np.isfinite(gradient).all():
        raise ValueError(f"Invalid gradient alignment: {directory}")
    return gradient


def tile(image):
    return Image.fromarray((image.permute(1, 2, 0).clamp(0, 1).numpy() * 255 + .5).astype(np.uint8))


def panel(images, labels, path, caption):
    w, h = images[0].size
    canvas = Image.new("RGB", (w * len(images), h + 36), "white")
    pen = ImageDraw.Draw(canvas)
    pen.text((6, 2), caption, fill="black")
    for index, (image, label) in enumerate(zip(images, labels)):
        canvas.paste(image, (index * w, 36))
        pen.text((index * w + 6, 18), label, fill="black")
    canvas.save(path)


@torch.no_grad()
def main(scene, fraction):
    output = HERE / "image_results" / scene / f"K_{fraction:g}"
    a_ply = Path(os.environ["S1"]) / "runs" / scene / f"A_{fraction:g}" / "point_cloud.ply"
    b_dir, c_dir = output / "B", output / "C"
    for directory in (b_dir, c_dir):
        if not (directory / "encode.json").exists():
            raise FileNotFoundError(directory / "encode.json")
    gate_path = output / "zero_gradient.json"
    if not gate_path.exists():
        raise RuntimeError(f"BLOCKED: zero-gradient official-render gate missing: {gate_path}")
    gate = json.loads(gate_path.read_text())
    if not gate["zero_gradient"] or not all(row["bitwise"] for row in gate["zero_gradient"]):
        raise RuntimeError("BLOCKED: zero-gradient official-render mismatch")
    for directory in (b_dir, c_dir):
        alignment = json.loads((directory / "alignment.json").read_text())
        assert alignment["gradient_rows_aligned"] and alignment["max_abs_reload_delta"] == 0
    # Official transforms remain on CUDA; photos stay on CPU until scored.
    original_cfg = s1.cfg
    def cpu_cfg(name):
        config = original_cfg(name)
        config.data_device = "cpu"
        return config
    s1.cfg = cpu_cfg
    args, initial, scene_obj = s1.load_scene(scene, ply=str(a_ply))

    cameras = scene_obj.getTestCameras()
    split = json.load(open(Path(os.environ["S1"]) / "runs" / scene / "split.json"))
    assert len(gate["zero_gradient"]) == len(cameras), "Zero-gradient gate did not cover every held-out view"
    assert [row["camera"] for row in gate["zero_gradient"]] == [camera.image_name for camera in cameras]
    assert [c.image_name for c in cameras] == split["test"], "Held-out camera split changed"
    assert [cameras[0].image_width, cameras[0].image_height] == split["wh"]
    crops = json.load(open(Path(os.environ["S1"]) / "runs" / scene / "crops.json"))
    retained = {0, len(cameras) // 2}
    retained.update(next(i for i, c in enumerate(cameras) if c.image_name == x["cam"]) for x in crops)
    lpips = LPIPS("vgg", "0.1").cuda().eval()
    runs = {}
    frames = {}
    bytes_dir = output / "A_bytes"
    exact_dir = output / "A_exact"
    for directory in (bytes_dir, exact_dir):
        if not (directory / "encode.json").exists():
            raise FileNotFoundError(directory / "encode.json")
    arm_sources = {"A": a_ply, "A_bytes": bytes_dir / "point_cloud.ply",
                   "B": b_dir / "point_cloud.ply", "C": c_dir / "point_cloud.ply"}
    for arm, ply in arm_sources.items():
        model = initial if arm == "A" else s1.GaussianModel(args.sh_degree)
        if arm != "A":
            model.load_ply(str(ply))
        count = len(model.get_xyz)
        if arm != "A_bytes":
            assert count == int(round(fraction * json.load(open(Path(os.environ["S1"]) / "runs" / scene / "G.json"))["N"]))
        gradient = load_gradient(b_dir if arm == "B" else c_dir, ply, count) if arm in ("B", "C") else None
        draw = (lambda camera: s1.rend(model, camera)) if gradient is None else (
            lambda camera: shaded_render(camera, model, s1.PIPE, s1.BG, gradient))
        torch.cuda.reset_peak_memory_stats()
        per_view = []
        frames[arm] = {}
        for index, camera in enumerate(cameras):
            image = draw(camera)
            photo = camera.original_image[:3].cuda().clamp(0, 1)
            per_view.append(dict(camera=camera.image_name,
                                 psnr=float(s1.psnr(image[None], photo[None])),
                                 ssim=float(fused_ssim(image[None], photo[None])),
                                 lpips=float(lpips(image[None], photo[None]))))
            if index in retained:
                frames[arm][index] = image.cpu()
        torch.cuda.synchronize()
        start = time.monotonic()
        for camera in cameras:
            draw(camera)
        torch.cuda.synchronize()
        fps = len(cameras) / (time.monotonic() - start)
        mean = {key: float(np.mean([row[key] for row in per_view])) for key in ("psnr", "ssim", "lpips")}
        meta_dir = {"A": exact_dir, "A_bytes": bytes_dir, "B": b_dir, "C": c_dir}[arm]
        meta = json.load(open(meta_dir / "encode.json"))
        runs[arm] = dict(count=count, ply_bytes=ply.stat().st_size,
                         sidecar_bytes=meta["sidecar_bytes"], total_bytes=meta["total_bytes"],
                         encode_seconds=meta["encode_seconds"], peak_encode_rss_gib=meta["peak_rss_gib"],
                         render_fps=fps, peak_render_gpu_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                         per_view=per_view, **mean)
        print(scene, fraction, arm, mean, "fps", fps, flush=True)
        if arm != "A":
            del model
            torch.cuda.empty_cache()
    output.mkdir(parents=True, exist_ok=True)
    mid = len(cameras) // 2
    names = ["photo", "A official", "A matched bytes", "B shaded trace", "C shaded choices"]
    photo = lambda i: cameras[i].original_image[:3].cpu().clamp(0, 1)
    for index in (0, mid):
        panel([tile(photo(index))] + [tile(frames[a][index]) for a in ("A", "A_bytes", "B", "C")],
              names, output / f"full_{index}.png", cameras[index].image_name)
    for crop in crops:
        index = next(i for i, c in enumerate(cameras) if c.image_name == crop["cam"])
        y, x, size = crop["y"], crop["x"], crop["size"]
        images = [photo(index)] + [frames[a][index] for a in ("A", "A_bytes", "B", "C")]
        panel([tile(image[:, y:y + size, x:x + size]) for image in images],
              names, output / f"crop_{crop['cam']}_{crop['kind']}.png",
              f"{crop['cam']} {crop['kind']} y={y} x={x}")
    result = dict(scene=scene, fraction=fraction, split=split, masks="full-frame, no masks",
                  camera_image_storage="cpu, moved to CUDA one view at a time",
                  renderer="official 3DGS CUDA + S12 per-pixel DC gradient",
                  arms=runs)
    with open(output / "quality.json", "w") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({arm: {key: runs[arm][key] for key in
                             ("count", "psnr", "ssim", "lpips", "total_bytes")}
                      for arm in runs}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", choices=("bicycle", "garden", "room"))
    parser.add_argument("fraction", type=float, choices=(.1, .25))
    arguments = parser.parse_args()
    main(arguments.scene, arguments.fraction)

"""Real-scene gates before S12 image evaluation."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ["S1"])
import s1
from render_shaded import render as shaded_render
from rollout import sha


def main(scene="room", fraction=.1):
    directory = HERE / "image_results" / scene / f"K_{fraction:g}" / "B"
    meta = json.load(open(directory / "encode.json"))
    ply = directory / "point_cloud.ply"
    sidecar = directory / "shading_v1.npz"
    with np.load(sidecar, allow_pickle=False) as data:
        assert int(data["version"][0]) == 1
        assert str(data["ply_sha256"]) == sha(ply) == meta["ply_sha256"]
        gradients = data["gradient"]
    assert gradients.shape == (meta["count"], 3, 2)
    original_cfg = s1.cfg
    def cpu_cfg(name):
        config = original_cfg(name)
        config.data_device = "cpu"
        return config
    s1.cfg = cpu_cfg
    _, model, scene_obj = s1.load_scene(scene, ply=str(ply))
    cams = scene_obj.getTestCameras()
    zero = np.zeros_like(gradients)
    results = []
    for camera in cams:
        official = s1.rend(model, camera)
        flat = shaded_render(camera, model, s1.PIPE, s1.BG, zero)
        delta = float((official - flat).abs().max())
        results.append(dict(camera=camera.image_name, max_abs=delta, bitwise=bool(torch.equal(official, flat))))
        assert torch.equal(official, flat), results
    result = dict(scene=scene, fraction=fraction, count=meta["count"],
                  official_ply_sha256=meta["ply_sha256"], zero_gradient=results)
    path = HERE / "image_results" / scene / f"K_{fraction:g}" / "zero_gradient.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(scene=scene, fraction=fraction, views=len(results), bitwise=True)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "room",
         float(sys.argv[2]) if len(sys.argv) > 2 else .1)

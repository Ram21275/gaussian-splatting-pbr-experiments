"""Phase 7 data check: are the three reference lights registered? Reads silhouettes and metadata only, never relit colours.
Run with any python that has numpy and pillow: verify7.py"""
import json, os
import numpy as np
from PIL import Image

RAW = "/media/kavinder/hdd3/RAM/gaussian-splatting/data/syn4r_raw/Synthetic4Relight"; CAMS = sorted([5 + 12 * i for i in range(16)] + [2 + 12 * i for i in range(16)] + [11 + 12 * i for i in range(16)])
for s in ("hotdog", "air_baloons", "chair", "jugs"):
    A = lambda f: Image.open(f"{RAW}/{s}/{f}"); worst = 1.; diff = 0; modes = set(); n = {l: sum(os.path.exists(f"{RAW}/{s}/{f}") for f in fs) for l, fs in (("C", [f"test/{i:03d}_rgba.png" for i in range(200)]), ("envmap6", [f"test_rli/envmap6_{i:03d}.png" for i in range(200)]), ("envmap12", [f"test_rli/envmap12_{i:03d}.png" for i in range(200)]))}
    for i in CAMS:
        im = {"C": A(f"test/{i:03d}_rgba.png"), "envmap6": A(f"test_rli/envmap6_{i:03d}.png"), "envmap12": A(f"test_rli/envmap12_{i:03d}.png")}; a = {k: np.array(v.convert("RGBA"))[..., 3] for k, v in im.items()}
        for k, v in im.items(): modes.add((k, v.mode, v.size, tuple(sorted((x, str(y)) for x, y in v.info.items() if x in ("gamma", "srgb", "icc_profile")))))
        for k in ("envmap6", "envmap12"): p, q = a["C"] >= 250, a[k] >= 250; worst = min(worst, (p & q).sum() / (p | q).sum()); diff = max(diff, int(np.abs(a["C"].astype(int) - a[k]).max()))
    t = json.load(open(f"{RAW}/{s}/transforms_test.json")); print(s, "images at 200 cameras", n, "| worst silhouette IoU against C over", len(CAMS), "cameras", round(float(worst), 5), "| largest alpha difference", diff, "| poses", len(t["frames"])); print("   ", sorted(modes))

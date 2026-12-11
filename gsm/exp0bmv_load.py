"""0B-MV loader: same dict layout as exp0_analyze.load. Feature keys 'normals' (G side) and 'iid' (M side) are reused by
gsm/exp0b.py; here 'normals' holds the chosen G stream and 'iid' holds the concatenated IDArb albedo + metallic-roughness streams."""
import torch
import torch.nn.functional as F
from .scene import cam_tensors, MV_CAMS

DATA = "data/exp0mv"


def load_mv(split, g_stream="imagedream"):
    r = torch.load(f"{DATA}/{split}.pt", weights_only=False)
    objs = r["objects"]; T = r["targets"]
    fg = T["mask"][..., 0] > 0.5
    w2c, _ = cam_tensors(MV_CAMS)
    ncam = F.normalize(torch.einsum("vij,nvhwj->nvhwi", w2c[:, :3, :3], T["normal_world"]), dim=-1)
    den = T["mask"].clamp(min=1e-3)
    geo = torch.cat([ncam, T["depth"] / den], -1)
    mat = torch.cat([T["albedo"] / den, T["rough"] / den, T["metal"] / den], -1)
    meta = dict(shape=torch.tensor([o[0] for o in objs]), mseed=torch.tensor([o[1] for o in objs]),
                regime=torch.tensor([0 if o[2] == "part" else 1 for o in objs]))
    fe = r["feats"]; perm = lambda x: x.float().permute(0, 1, 3, 4, 2)
    Gs = {"imagedream": fe["imagedream"], "idarb_normal": fe["normal"]}[g_stream]
    feats = {"normals": {l: perm(v) for l, v in Gs.items()},
             "iid": {l: torch.cat([perm(fe["albedo"][l]), perm(fe["mro"][l])], -1) for l in fe["albedo"]},
             "imagedream": {l: perm(v) for l, v in fe["imagedream"].items()},
             "idarb_albedo": {l: perm(v) for l, v in fe["albedo"].items()},
             "idarb_mro": {l: perm(v) for l, v in fe["mro"].items()},
             "idarb_normal": {l: perm(v) for l, v in fe["normal"].items()}}
    return dict(n=len(objs), fg=fg, geo=geo, mat=mat, part=T["part"][..., 0], matid=T["matid"][..., 0], feats=feats, meta=meta, raw=r)

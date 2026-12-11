"""Experiment 0B qualitative cross-decoding panels (test split, seed 0, k=16, selected lambda).
  python -m gsm.exp0b_figures --protocol black|grey
"""
import argparse, json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .exp0b import build, Heads, joint_width

K = 16


def load_net(out, kind, lam, dev):
    ck = torch.load(f"{out}/ckpt/{kind}_k{K}_lam{lam}_s0.pt", weights_only=False)
    net = Heads(kind, K, joint_h=ck["joint_h"]).to(dev); net.load_state_dict(ck["state_dict"]); return net.eval()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--protocol", default="black"); a = ap.parse_args()
    out = f"outputs/exp0b/{a.protocol}"; dev = "cuda"
    dec = json.load(open(f"{out}/decision.json"))
    lam2 = dec["selection_val"]["C2"]["chosen"] or 1.0; lam4 = dec["selection_val"]["C4"]["chosen"] or 1.0
    R, _, _ = build(a.protocol, dev); ev = R["test"]
    nets = {"C1": load_net(out, "C1", 0.0, dev), f"C2 λ={lam2}": load_net(out, "C2", lam2, dev),
            f"C4 λ={lam4}": load_net(out, "C4", lam4, dev), "C3 joint": load_net(out, "C3", 0.0, dev)}
    objs = ev.objects; s0 = objs[0][0]
    ids = [i for i, o in enumerate(objs) if o[0] == s0 and o[2] == "part"][:2] + [i for i, o in enumerate(objs) if o[0] == s0 and o[2] == "partition"][:1]
    def grid(vals, oi):
        sel = (ev.obj == oi) & (ev.pos[:, 0] == 0)
        img = torch.zeros(16, 16, vals.shape[1]); p = ev.pos[sel]
        img[p[:, 1], p[:, 2]] = vals[sel.to(vals.device)].cpu().float(); return img
    nrm = lambda x: (F.normalize(x[..., :3], dim=-1) * 0.5 + 0.5) * (x[..., :3].abs().sum(-1, keepdim=True) > 0)
    alb = lambda x: x[..., :3].clamp(0, 1) ** (1 / 2.2)
    for attr in ["geometry", "material"]:
        cols = ["GT"]
        preds = {}
        for name, net in nets.items():
            zg, zm = net.codes(ev.G, ev.M)
            if name == "C3 joint":
                preds[f"{name}"] = net.Dgeo(zg) if attr == "geometry" else net.Dmat(zg)
            else:
                nat = net.Dgeo(zg) if attr == "geometry" else net.Dmat(zm)
                if name.startswith("C4"):
                    h = K // 2
                    sh = lambda z: torch.cat([z[:, :h], torch.zeros_like(z[:, h:])], -1)
                    crs = net.Dgeo(sh(zm)) if attr == "geometry" else net.Dmat(sh(zg))
                    cname = "cross (shared half)"
                else:
                    crs = net.Dgeo(zm) if attr == "geometry" else net.Dmat(zg)
                    cname = "cross"
                src_n, src_c = ("z_g", "z_m") if attr == "geometry" else ("z_m", "z_g")
                preds[f"{name}\nnative {src_n}"] = nat; preds[f"{name}\n{cname} {src_c}"] = crs
        gt = ev.geo if attr == "geometry" else ev.mat
        fig, axs = plt.subplots(len(ids), 1 + len(preds), figsize=(1.35 * (1 + len(preds)), 1.5 * len(ids)))
        for r, oi in enumerate(ids):
            fgm = (grid(torch.ones(len(ev.obj), 1, device=ev.G.device), oi) > 0).float()
            show = (lambda x: nrm(x) * fgm) if attr == "geometry" else (lambda x: alb(x) * fgm)
            panels = [("GT", grid(gt, oi))] + [(n, grid(p, oi)) for n, p in preds.items()]
            for c, (n, im) in enumerate(panels):
                axs[r, c].imshow(show(im).numpy(), interpolation="nearest"); axs[r, c].axis("off")
                if r == 0: axs[r, c].set_title(n, fontsize=6)
            o = objs[oi]; axs[r, 0].text(-2, 8, f"{o[2]}\nmat {o[1]}", fontsize=6, ha="right", va="center")
        fig.suptitle(f"Exp 0B ({a.protocol}): {attr} decoded by the common decoder from each code; test shape {s0}, view 0, seed 0, k={K}. "
                     f"'cross' = decoder never trained on that code", fontsize=8)
        fig.savefig(f"{out}/qualitative_{attr}_test.png", dpi=150, bbox_inches="tight"); plt.close(fig)
        print("wrote", f"{out}/qualitative_{attr}_test.png")


if __name__ == "__main__":
    main()

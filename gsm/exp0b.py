"""Experiment 0B: learned shared representation (experiments/meeting/EXP0B_PLAN.md, incl. revision R1).

Independent projection heads E_g(G)->z_g, E_m(M)->z_m with COMMON decoders D_geo, D_mat.
Variants: C1 indep, C2 align(lam), C3 joint E([G,M]), C4 shared+private align(lam), C5 shuffled-align(lam),
C6 all-paths ceiling. Train once per (variant,k,lam,seed); evaluate on val AND test (selection uses val only).

  python -m gsm.exp0b run --protocol black|grey
"""
import argparse, csv, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .exp0_analyze import load, pca_fit, subsample, pairing, mlp

LAYER, PCA_DIM, HD, STEPS, BS, LR = "up2", 256, 256, 3000, 4096, 1e-3
KS, LAMS, SEEDS = [8, 16, 32], [0.1, 1.0, 10.0], [0, 1, 2]
METRICS = ["normal_deg", "depth_mae", "albedo_mae", "rough_mae", "metal_mae"]
ENC_H = 256          # per-source encoder hidden width (C1,C2,C4,C5,C6)


def mlp_params(i, h, o):
    return i * h + h + h * h + h + h * o + o


# ------------------------------------------------------------------ data
class Rows:
    """Foreground patch rows of one split: standardised PCA features + GT targets + bookkeeping."""

    def __init__(self, D, pg, pm, sg, sm, dev):
        fg = D["fg"]
        idx = torch.nonzero(fg)
        self.obj = idx[:, 0]; self.pos = idx[:, 1:]
        self.shape = D["meta"]["shape"][self.obj]; self.regime = D["meta"]["regime"][self.obj]
        self.mseed = D["meta"]["mseed"][self.obj]
        G = (D["feats"]["normals"][LAYER][fg] - pg[0]) @ pg[1]
        M = (D["feats"]["iid"][LAYER][fg] - pm[0]) @ pm[1]
        self.G = ((G - sg[0]) / sg[1]).float().to(dev); self.M = ((M - sm[0]) / sm[1]).float().to(dev)
        self.geo = D["geo"][fg].float().to(dev); self.mat = D["mat"][fg].float().to(dev)
        self.objects = D["raw"]["objects"]; self.n_obj = D["n"]
        self.D = D

    def shuffled_alignment_pairs(self, seed=0):
        """C5: (row of G in object i, row of M at the same (view,r,c) in a different-shape object, same regime)."""
        perm = pairing(self.D, "any", seed)
        fg = self.D["fg"]; both = fg & fg[perm]
        lut = torch.full(fg.shape, -1, dtype=torch.long); lut[fg] = torch.arange(int(fg.sum()))
        idx = torch.nonzero(both)
        gi = lut[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]]
        mi = lut[perm[idx[:, 0]], idx[:, 1], idx[:, 2], idx[:, 3]]
        assert (gi >= 0).all() and (mi >= 0).all()
        return gi, mi


# ------------------------------------------------------------------ model
class Heads(nn.Module):
    def __init__(self, kind, k, d=PCA_DIM, joint_h=None):
        super().__init__()
        self.kind, self.k = kind, k
        if kind == "C3":
            self.E = mlp(2 * d, joint_h, k)
        else:
            self.Eg, self.Em = mlp(d, ENC_H, k), mlp(d, ENC_H, k)
        self.Dgeo, self.Dmat = mlp(k, HD, 4), mlp(k, HD, 5)

    def codes(self, G, M):
        if self.kind == "C3":
            z = self.E(torch.cat([G, M], -1)); return z, z
        return self.Eg(G), self.Em(M)


def joint_width(k, d=PCA_DIM):
    target = 2 * mlp_params(d, ENC_H, k)
    return min(range(16, 4096), key=lambda h: abs(mlp_params(2 * d, h, k) - target))


def geo_loss(p, t):
    return (1 - F.cosine_similarity(p[:, :3], t[:, :3], dim=-1)).mean() + (p[:, 3] - t[:, 3]).abs().mean()


def mat_loss(p, t):
    return (p - t).abs().mean()


def vicreg(z):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var = F.relu(1 - std).mean()
    cov = (z.T @ z) / (len(z) - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var + (off ** 2).sum() / z.shape[1]


def private_dropout(z, k):
    """C4: zero the private half (dims k/2:) with prob 0.5 per sample."""
    keep = (torch.rand(len(z), 1, device=z.device) > 0.5).float()
    mask = torch.cat([torch.ones(len(z), k // 2, device=z.device), keep.expand(-1, k - k // 2)], -1)
    return z * mask


def train_run(kind, k, lam, seed, tr, align_pairs=None, dev="cuda"):
    torch.manual_seed(seed); np.random.seed(seed)
    net = Heads(kind, k, joint_h=joint_width(k) if kind == "C3" else None).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    n = len(tr.G); log = []
    for it in range(STEPS):
        i = torch.randint(0, n, (BS,), device=dev)
        zg, zm = net.codes(tr.G[i], tr.M[i])
        if kind == "C3":
            loss = geo_loss(net.Dgeo(zg), tr.geo[i]) + mat_loss(net.Dmat(zg), tr.mat[i]); la = torch.zeros(())
        else:
            dg, dm = (private_dropout(zg, k), private_dropout(zm, k)) if kind == "C4" else (zg, zm)
            loss = geo_loss(net.Dgeo(dg), tr.geo[i]) + mat_loss(net.Dmat(dm), tr.mat[i])
            if kind == "C6":                                         # all four paths supervised
                loss = loss + geo_loss(net.Dgeo(zm), tr.geo[i]) + mat_loss(net.Dmat(zg), tr.mat[i])
            loss = loss + vicreg(zg) + vicreg(zm)
            la = torch.zeros((), device=dev)
            if kind in ("C2", "C4"):
                a, b = (zg, zm) if kind == "C2" else (zg[:, : k // 2], zm[:, : k // 2])
                la = ((a - b) ** 2).sum(-1).mean() / a.shape[1]
            elif kind == "C5":
                j = torch.randint(0, len(align_pairs[0]), (BS,), device=dev)
                a = net.Eg(tr.G[align_pairs[0][j]]); b = net.Em(tr.M[align_pairs[1][j]])
                la = ((a - b) ** 2).sum(-1).mean() / k
            loss = loss + lam * la
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 500 == 0 or it == STEPS - 1:
            log.append(dict(step=it, loss=float(loss), align=float(la)))
    return net.eval(), log


# ------------------------------------------------------------------ evaluation
def row_err(p, gt_geo=None, gt_mat=None):
    if gt_geo is not None:
        ang = torch.rad2deg(torch.acos((F.normalize(p[:, :3], dim=-1) * gt_geo[:, :3]).sum(-1).clamp(-1, 1)))
        return {"normal_deg": ang, "depth_mae": (p[:, 3] - gt_geo[:, 3]).abs()}
    return {"albedo_mae": (p[:, :3] - gt_mat[:, :3]).abs().mean(-1), "rough_mae": (p[:, 3] - gt_mat[:, 3]).abs(),
            "metal_mae": (p[:, 4] - gt_mat[:, 4]).abs()}


@torch.no_grad()
def evaluate(net, ev, k):
    zg, zm = net.codes(ev.G, ev.M)
    paths = {}
    if net.kind == "C3":
        paths["joint"] = {**row_err(net.Dgeo(zg), gt_geo=ev.geo), **row_err(net.Dmat(zg), gt_mat=ev.mat)}
    else:
        paths["native"] = {**row_err(net.Dgeo(zg), gt_geo=ev.geo), **row_err(net.Dmat(zm), gt_mat=ev.mat)}
        paths["cross"] = {**row_err(net.Dgeo(zm), gt_geo=ev.geo), **row_err(net.Dmat(zg), gt_mat=ev.mat)}
        if net.kind == "C4":
            sh = lambda z: torch.cat([z[:, : k // 2], torch.zeros_like(z[:, k // 2:])], -1)
            paths["cross_sharedonly"] = {**row_err(net.Dgeo(sh(zm)), gt_geo=ev.geo), **row_err(net.Dmat(sh(zg)), gt_mat=ev.mat)}
            paths["native_sharedonly"] = {**row_err(net.Dgeo(sh(zg)), gt_geo=ev.geo), **row_err(net.Dmat(sh(zm)), gt_mat=ev.mat)}
    # per-object means + row counts
    per_obj = {}
    cnt = torch.bincount(ev.obj, minlength=ev.n_obj).float()
    for pname, errs in paths.items():
        per_obj[pname] = {m: (torch.zeros(ev.n_obj, device=v.device).index_add_(0, ev.obj.to(v.device), v) / cnt.to(v.device)).cpu()
                          for m, v in errs.items()}
    # collapse stats + retrieval (code spaces)
    stats = {}
    for name, z in [("z_g", zg), ("z_m", zm)]:
        zc = z - z.mean(0); std = zc.std(0)
        s = torch.linalg.svdvals(zc.cpu().double()); p = s / s.sum()
        stats[name] = dict(min_std=float(std.min()), frac_low_var=float((std < 0.05).float().mean()),
                           eff_rank=float(torch.exp(-(p * torch.log(p + 1e-12)).sum())), mean_std=float(std.mean()))
    if net.kind != "C3":
        stats["align_mse_per_dim"] = float(((zg - zm) ** 2).mean())
        stats["retrieval"] = retrieval(zg, zm, ev)
    return per_obj, cnt, stats


def obj_codes(z, ev):
    """object embedding: per-view mean of foreground-patch codes, concatenated over 3 views"""
    V = ev.D["fg"].shape[1]
    out = torch.zeros(ev.n_obj, V, z.shape[1], device=z.device); c = torch.zeros(ev.n_obj, V, 1, device=z.device)
    o, v = ev.obj.to(z.device), ev.pos[:, 0].to(z.device)
    out.index_put_((o, v), z, accumulate=True); c.index_put_((o, v), torch.ones(len(z), 1, device=z.device), accumulate=True)
    return (out / c.clamp(min=1)).reshape(ev.n_obj, -1)


def retrieval(zg, zm, ev):
    q, c = obj_codes(zg, ev), obj_codes(zm, ev)
    q = F.normalize(q - q.mean(0), dim=-1); c = F.normalize(c - c.mean(0), dim=-1)
    S = (q @ c.T).cpu(); n = len(S)
    meta = ev.D["meta"]; key = meta["shape"] * 2 + meta["regime"]; same = key[:, None] == key[None]
    hit_all = (S.argmax(1) == torch.arange(n)).float()
    hit_same = (S.masked_fill(~same, -1e9).argmax(1) == torch.arange(n)).float()
    return dict(hit_all=hit_all.tolist(), hit_same=hit_same.tolist(), r1_all=float(hit_all.mean()),
                r1_same=float(hit_same.mean()), chance_same=float((1 / same.sum(1).float()).mean()))


@torch.no_grad()
def latency(net, ev, reps=50):
    G, M = ev.G[:4096], ev.M[:4096]; ts = []
    for r in range(reps + 5):
        torch.cuda.synchronize(); t = time.perf_counter()
        zg, zm = net.codes(G, M); net.Dgeo(zg); net.Dmat(zm); torch.cuda.synchronize()
        if r >= 5: ts.append((time.perf_counter() - t) * 1000)
    return dict(heads_ms_median=float(np.median(ts)), heads_ms_p95=float(np.percentile(ts, 95)))


# ------------------------------------------------------------------ main
def build(protocol, dev):
    if protocol.startswith("mv"):        # 0B-MV: protocol "mv" (ImageDream vs IDArb PBR) or "mv_idarbnormal" (within-IDArb)
        from .exp0bmv_load import load_mv
        g_stream = "idarb_normal" if protocol == "mv_idarbnormal" else "imagedream"
        TR, VA, TE = [load_mv(s_, g_stream) for s_ in ("train", "val", "test")]
    else:
        suf = "_grey" if protocol == "grey" else ""
        TR, VA, TE = load("train" + suf), load("val" + suf), load("test" + suf)
    from .exp0_analyze import flat
    gtr, _ = flat(TR["feats"]["normals"][LAYER], TR["fg"]); mtr, _ = flat(TR["feats"]["iid"][LAYER], TR["fg"])
    sub = subsample(len(gtr), 60000)
    pg, pm = pca_fit(gtr[sub], PCA_DIM), pca_fit(mtr[sub], PCA_DIM)
    Gp, Mp = (gtr - pg[0]) @ pg[1], (mtr - pm[0]) @ pm[1]
    sg, sm = (Gp.mean(0), Gp.std(0) + 1e-6), (Mp.mean(0), Mp.std(0) + 1e-6)
    bundle = dict(protocol=protocol, layer=LAYER, pca_g=pg, pca_m=pm, std_g=sg, std_m=sm, pca_dim=PCA_DIM,
                  fit_on="train objects only", n_train_rows=len(gtr))
    # shape-grouped split audit
    s_tr, s_va, s_te = [set(D["meta"]["shape"].tolist()) for D in (TR, VA, TE)]
    assert not (s_tr & s_va or s_tr & s_te or s_va & s_te), "shape leakage across splits"
    return {n: Rows(D, pg, pm, sg, sm, dev) for n, D in [("train", TR), ("val", VA), ("test", TE)]}, bundle, TR


def run(protocol, dev="cuda", only=None, tag=""):
    out = f"outputs/exp0b/{protocol}{tag}"; os.makedirs(f"{out}/ckpt", exist_ok=True)
    t0 = time.time()
    R, bundle, TR = build(protocol, dev)
    torch.save(bundle, f"{out}/representation_preproc.pt")
    mean_g, mean_m = R["train"].geo.mean(0), R["train"].mat.mean(0)
    c5_pairs = R["train"].shuffled_alignment_pairs(seed=0)
    c5_pairs = (c5_pairs[0].to(dev), c5_pairs[1].to(dev))
    configs = []
    for k in KS:
        configs += [("C1", k, 0.0), ("C3", k, 0.0), ("C6", k, 0.0)]
        configs += [(v, k, lam) for v in ["C2", "C4", "C5"] for lam in LAMS]
    if only:
        configs = [c for c in configs if c[0] in only]
    rows, runs = [], []
    # mean-predictor reference rows (per object), per split
    for split in ["val", "test"]:
        ev = R[split]
        per = {**row_err(mean_g.expand_as(ev.geo).clone(), gt_geo=ev.geo), **row_err(mean_m.expand_as(ev.mat).clone(), gt_mat=ev.mat)}
        cnt = torch.bincount(ev.obj, minlength=ev.n_obj).float()
        for oi in range(ev.n_obj):
            o = ev.objects[oi]
            rows.append(dict(split=split, variant="mean_predictor", k=0, lam=0, seed=-1, path="mean", object=oi,
                             shape=o[0], mseed=o[1], regime=o[2], n_rows=int(cnt[oi]),
                             **{m: float((torch.zeros(ev.n_obj, device=v.device).index_add_(0, ev.obj.to(v.device), v) / cnt.to(v.device))[oi]) for m, v in per.items()}))
    for (kind, k, lam) in configs:
        for seed in SEEDS:
            t1 = time.time()
            net, log = train_run(kind, k, lam, seed, R["train"], c5_pairs if kind == "C5" else None, dev)
            name = f"{kind}_k{k}_lam{lam}_s{seed}"
            torch.save(dict(state_dict=net.state_dict(), kind=kind, k=k, lam=lam, seed=seed, protocol=protocol,
                            joint_h=joint_width(k) if kind == "C3" else None, enc_h=ENC_H, dec_h=HD, steps=STEPS,
                            bs=BS, lr=LR, log=log), f"{out}/ckpt/{name}.pt")
            rec = dict(name=name, kind=kind, k=k, lam=lam, seed=seed, params=sum(p.numel() for p in net.parameters()),
                       train_seconds=time.time() - t1, log=log, **latency(net, R["val"]))
            for split in ["val", "test"]:
                ev = R[split]
                per_obj, cnt, stats = evaluate(net, ev, k)
                rec[f"stats_{split}"] = stats
                for pname, mets in per_obj.items():
                    for oi in range(ev.n_obj):
                        o = ev.objects[oi]
                        rows.append(dict(split=split, variant=kind, k=k, lam=lam, seed=seed, path=pname, object=oi,
                                         shape=o[0], mseed=o[1], regime=o[2], n_rows=int(cnt[oi]),
                                         **{m: float(v[oi]) for m, v in mets.items()}))
            runs.append(rec)
            sv = rec["stats_val"]
            print(f"{name} params={rec['params']} {time.time() - t1:.0f}s total={time.time() - t0:.0f}s "
                  f"effrank_g={sv['z_g']['eff_rank']:.1f} R1same={sv.get('retrieval', {}).get('r1_same', float('nan')):.2f}", flush=True)
    with open(f"{out}/per_object.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "variant", "k", "lam", "seed", "path", "object", "shape", "mseed",
                                           "regime", "n_rows"] + METRICS)
        w.writeheader(); w.writerows(rows)
    json.dump(dict(protocol=protocol, layer=LAYER, pca=PCA_DIM, ks=KS, lams=LAMS, seeds=SEEDS, steps=STEPS, bs=BS, lr=LR,
                   enc_h=ENC_H, dec_h=HD, runs=runs, seconds=time.time() - t0), open(f"{out}/runs.json", "w"), indent=1)
    print("done", time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--protocol", default="black")
    ap.add_argument("--only", nargs="*"); ap.add_argument("--steps", type=int); ap.add_argument("--ks", type=int, nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.steps: STEPS = a.steps
    if a.ks: KS = a.ks
    if a.seeds: SEEDS = a.seeds
    run(a.protocol, only=a.only, tag=a.tag)

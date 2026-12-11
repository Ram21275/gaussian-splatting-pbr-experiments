"""Phase 6 Part A tables: closure gate, single swaps, Shapley shares. usage: decomp6_analyze.py   (numpy, pandas)"""
import itertools, json, math, os
import numpy as np, pandas as pd

D = "/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase6/"; OBJ = [s for s in ("hotdog", "air_baloons", "chair", "jugs") if os.path.exists(f"{D}{s}_decomp.json")]; LI = ("envmap6", "envmap12")
runs = {s: json.load(open(f"{D}{s}_decomp.json")) for s in OBJ}; d = pd.DataFrame([r for s in OBJ for r in runs[s]["rows"]]); pd.options.display.width = 200; REFN = "surfel"
def E(s, l, N, M, L, T, col="mse"): return IX[col][(s, l, N, M, L, T)]
IX = {c: d.set_index(["scene", "light", "N", "M", "L", "T"])[c].to_dict() for c in ("mse", "mse_raw")}
G = dict(N="gains", M="gains", L="official", T=0); R = dict(N=REFN, M="gt", L="linear", T=3)


def shapley(s, l, col="mse", refn=REFN):
    """Share of (GAINS MSE - closure MSE) per factor, averaged over all orders."""
    f = dict(R, N=refn); out = dict.fromkeys(G, 0.)
    for o in itertools.permutations(G):
        x = dict(G); e = E(s, l, **x, col=col)
        for k in o: x[k] = f[k]; n = E(s, l, **x, col=col); out[k] += (e - n) / 24; e = n
    return out, E(s, l, **G, col=col), E(s, l, **f, col=col)


if __name__ == "__main__":
    for col, refn in (("mse", "surfel"), ("mse", "mesh"), ("mse_raw", "surfel")):
        print(f"\n=== {'official alignment' if col=='mse' else 'no alignment'}, reference normals: {refn} ==="); rows = []
        for s in OBJ:
            for l in LI: sh, g, c = shapley(s, l, col, refn); rows.append(dict(scene=s, light=l, gains=g ** .5, closure=c ** .5, ratio=(c / g) ** .5, **{k: 100 * v / g for k, v in sh.items()}))
        t = pd.DataFrame(rows); print("RMSE, closure ratio (gate: object mean <= 0.5), and Shapley change as % of GAINS MSE"); print(t.round(3).to_string()); m = t.groupby("scene")[["ratio", "N", "M", "L", "T"]].mean().reindex(OBJ); print(m.round(2).to_string()); print("gate", (m.ratio <= .5).to_dict()); print("equal-object", m.mean().round(2).to_dict())
    print("\nRMSE ladder (aligned): one factor swapped from GAINS | one factor reverted from the reference"); rows = []
    for s in OBJ:
        for l in LI:
            e = lambda x: E(s, l, **x) ** .5; rows.append(dict(scene=s, light=l, gains=e(G), **{f"+{k}": e({**G, k: R[k]}) for k in G}, ref=e(R), **{f"-{k}": e({**R, k: G[k]}) for k in G}, **{f"refT{t}": e({**R, "T": t}) for t in (0, 1, 2, 3)}))
    print(pd.DataFrame(rows).round(4).to_string())
    print("\nnormal angle, degrees (hit share, GAINS-surfel mean, GAINS-mesh, surfel-mesh, GAINS-surfel median, alpha)"); print({s: np.mean(runs[s]["stats"], 0).round(2).tolist() for s in OBJ})

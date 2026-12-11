"""Tables for the Phase 4 audit. Writes the merged per-direction rows to results/gains/phase4_audit_rows.csv."""
import glob, json, os
import numpy as np, pandas as pd

SRC = "/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase4_audit/"
DST = "/home/kavinder/RAM/gaussian-splatting/results/gains/"
SC = ["hotdog", "air_baloons", "chair", "jugs"]; ST = ["P1", "P2", "P3", "P4", "P5", "P5j"]
PAIRS = [(a, b) for a in ("P5", "P5j") for b in ("P1", "P2", "P3", "P4")]

d = pd.concat([pd.read_csv(SRC + s + ".csv") for s in SC], ignore_index=True)
d.to_csv(DST + "phase4_audit_rows.csv", index=False)
L = [c[6:] for c in d if c.startswith("local_") and c != "local_fitted"]
d["m"] = d.strategy.str.split("_").str[0]
for k in ("local", "fg", "fg_unmasked"): d[k] = d[[f"{k}_{l}" for l in L]].mean(axis=1)
ok = d[d.reached == 1]
rng = np.random.default_rng(0)


def per_patch(x, col="local"): return x.groupby(["scene", "patch", "m"])[col].mean().unstack().reindex(columns=ST)


def ratio_row(R, a, b):
    v = np.log(R[a] / R[b]).dropna(); s = v.groupby(level=0); med = lambda q: float(np.exp(np.median(q)))
    boot = np.exp(np.median(v.values[rng.integers(0, len(v), (5000, len(v)))], 1)); lo, hi = np.percentile(boot, [2.5, 97.5])
    by = {k: med(q) for k, q in s}; loo = [med(v[v.index.get_level_values(0) != k]) for k in SC if k in by]
    eq = float(np.exp(np.mean([np.log(x) for x in by.values()])))
    return f"{a+'/'+b:8s} {med(v):5.3f} [{lo:.3f}, {hi:.3f}] n={len(v):2d} | " + " ".join(f"{by.get(k, np.nan):5.2f}({int((v.index.get_level_values(0)==k).sum()):2d})" for k in SC) + f" | equal-object {eq:.3f} | leave-one-out {min(loo):.3f} to {max(loo):.3f}"


print("PHASE 4 AUDIT: trained operating point, captured-view budget 0.005, six unseen lights, 8 captured views")
print(f"Gram matrices recomputed with the Phase 4 mask match the stored ones to {d.gram_relerr_vs_phase4.max():.1e} (relative)\n")
print("1. Rendered capture RMS at the matched radius (target 0.005)")
for t in ("historical", "corrected"):
    q = ok[ok.set == t]
    print(f"   {t:10s} directions, Phase 4 interpolated radius: median {q.capture_rms_at_interp.median():.5f}, 5-95% {q.capture_rms_at_interp.quantile(.05):.5f} to {q.capture_rms_at_interp.quantile(.95):.5f}, range {q.capture_rms_at_interp.min():.5f} to {q.capture_rms_at_interp.max():.5f} | solved radius: {q.capture_rms.min():.6f} to {q.capture_rms.max():.6f}")
print("   Phase 4 as published (interpolated radius, Phase 4 masks), for reference: P5/P1 1.19 [1.02, 1.39], P5/P4 0.74 [0.59, 0.78], P5j/P1 1.66 [1.55, 1.81], P5j/P3 1.49 [1.32, 1.81], P5j/P4 1.03 [1.02, 1.05]")
print("\n2. Effect of the Jacobian mask on the directions (|cosine| between historical and corrected)")
J = [x for s in SC for x in json.load(open(SRC + s + "_dirs.json"))]; H = {(x["scene"], x["patch"]): x for x in J if x["set"] == "historical"}; C = {(x["scene"], x["patch"]): x for x in J if x["set"] == "corrected"}
for m in ST[1:]:
    q = np.array([abs(np.dot(H[k]["dirs"][m], C[k]["dirs"][m])) for k in H]); print(f"   {m:4s} median {np.median(q):.4f}  min {q.min():.4f}  patches below 0.99: {(q < .99).sum()}")
share = {t: [np.square(x["dirs"]["P5"][:2]).sum() for x in X.values()] for t, X in (("historical", H), ("corrected", C))}
print("   P5 weight on roughness > 0.9:", {t: int(sum(x["dirs"]["P5"][5] ** 2 > .9 for x in X.values())) for t, X in (("historical", H), ("corrected", C))}, "| max normal share of P5:", {t: round(float(max(v)), 4) for t, v in share.items()})
print("\n3. Foreground RMS: numerator masked to the foreground vs Phase 4 (unmasked), x1000, corrected directions at the solved radius")
for m in ST:
    q = ok[(ok.set == "corrected") & (ok.m == m)]; print(f"   {m:4s} masked {1000*q.fg.median():.4f}  unmasked {1000*q.fg_unmasked.median():.4f}  median inflation {100*(q.fg_unmasked/q.fg-1).median():.2f}%  max {100*(q.fg_unmasked/q.fg-1).max():.1f}%")
for t, label in (("historical", "HISTORICAL directions, exact radius and masks"), ("corrected", "CORRECTED directions, exact radius and masks")):
    q = ok[ok.set == t]; a = d[d.set == t]
    print(f"\n4. {label}")
    print("   sign and patch reach (signed directions reaching 0.005 within radius 0.4; patches with at least one sign)")
    for m in ST:
        z = a[a.m == m]; print(f"   {m:4s} + {z[z.sign==1].reached.mean():.2f}  - {z[z.sign==-1].reached.mean():.2f}  patches {z[z.reached==1].groupby(['scene','patch']).ngroups}/54  " + " ".join(f"{s} {z[(z.scene==s)&(z.reached==1)].patch.nunique()}/{z[z.scene==s].patch.nunique()}" for s in SC) + f"  median radius {z[z.reached==1].radius.median():.3f}")
    for col, name in (("local", "local"), ("fg", "foreground, masked")):
        R = per_patch(q, col); print(f"   paired ratios of relighting RMS ({name}): median [95% patch bootstrap] n | {' '.join(SC)} (n) | equal-object geometric mean | leave-one-object-out range")
        for x in PAIRS: print("     " + ratio_row(R, *x))
    print("   same, by sign: only signs that reach the budget for both strategies")
    for sg in (1, -1):
        R = per_patch(q[q.sign == sg])
        for x in (("P5", "P4"), ("P5j", "P4"), ("P5j", "P3")):
            n = int((R[x[0]] / R[x[1]]).notna().sum()); print(f"     sign {sg:+d} " + (ratio_row(R, *x) if n >= 5 else f"{x[0]}/{x[1]}: only {n} patches"))

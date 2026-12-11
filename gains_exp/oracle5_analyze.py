"""Phase 5 tables and decision, following experiments/PHASE5_PROTOCOL.md. Usage: oracle5_analyze.py [--native-orient] [--no-align] [scene ...]"""
import json, sys
import numpy as np, pandas as pd

SRC = "/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase5/"; DST = "/home/kavinder/RAM/gaussian-splatting/results/gains/"
NOAL = "--no-align" in sys.argv; TAG = ("_native" if "--native-orient" in sys.argv else "") + ("_noalign" if NOAL else ""); SC = [a for a in sys.argv[1:] if not a.startswith("-")] or ["hotdog", "air_baloons", "chair", "jugs"]
M = ["RAND", "CAP", "PROBE", "RA-N", "RA-M", "RA-J"]; TAU = .005; MARGIN = .02; rng = np.random.default_rng(0)
R = [json.load(open(SRC + s + TAG + ".json")) for s in SC]
d = pd.concat([pd.DataFrame(r["rows"]).assign(object=r["scene"]) for r in R], ignore_index=True); I = [dict(p, object=r["scene"]) for r in R for p in r["patches"]]; J = [p for p in I if not p["excluded"]]
for g, a, b in (("gain", "test", "base_test"), ("gain_same", "same_light", "base_same"), ("gain_fit", "fit_obj", "base_fit")): d[g] = 1 - d[a] / d[b]
d["zero"] = d.step < 1e-9; d["at_radius"] = d.step > .2 * .98; d["at_tol"] = d.capture_change > d.tau * .98; d["worse"] = d.gain < 0; d["photo_delta"] = d.photo_rms - d.photo_base
if len(SC) == 4:
    o = d.drop(columns=["v"]).copy()
    for i, n in enumerate(["n1", "n2", "aR", "aG", "aB", "rough", "metal"]): o["v_" + n] = [x[i] for x in d.v]
    o.to_csv(DST + f"phase5_rows{TAG or '_shipped'}.csv.gz", index=False, float_format="%.6g", compression={"method": "gzip", "mtime": 0})
KEY = ["object", "patch", "fit_light"]


def table(m, k, tau, col="gain"):
    """Per-patch values by fold; random draws averaged."""
    return d[(d.method == m) & (d.k == k) & (d.tau == tau)].groupby(KEY)[col].mean()


def obj(x): return x.groupby(level=["object", "patch"]).mean().groupby(level=0).mean().reindex(SC)
def ci(x):
    y = x.groupby(level=["object", "patch"]).mean(); b = [np.mean([rng.choice(v.values, len(v)).mean() for _, v in y.groupby(level=0)]) for _ in range(3000)]; return np.percentile(b, [2.5, 97.5])


def compare(a, b):
    """The protocol's 'beats' test on a paired difference in gain."""
    x = a - b; o = obj(x); fold = [obj(x[x.index.get_level_values("fit_light") == l]).mean() for l in ("envmap6", "envmap12")]
    loo = [o.drop(s).mean() for s in SC] if len(SC) > 1 else [o.mean()]; n = int((o > 0).sum())
    win = o.mean() >= MARGIN and min(fold) > 0 and n >= min(3, len(SC)) and min(loo) > 0; l, h = ci(x)
    return win, f"{100*o.mean():+6.2f} [{100*l:+.2f}, {100*h:+.2f}]  folds {100*fold[0]:+.2f} / {100*fold[1]:+.2f}  objects " + " ".join(f"{100*v:+.2f}" for v in o) + f"  leave-one-out {100*min(loo):+.2f} to {100*max(loo):+.2f}  {'BEATS' if win else 'no'}"


print(f"PHASE 5 ORACLE {'native orientation (amendment 1)' if 'native' in TAG else 'orientation as shipped'}{', no alignment (sensitivity run)' if NOAL else ''}  objects: {' '.join(SC)}")
print(f"patches {len(J)} used, {len(I)-len(J)} excluded | fast shading vs full renderer: max {max(r.get('renderer_check', np.nan) for r in R):.1e}")
print("alignment scale (RGB), test cameras:", {r["scene"]: {l: np.round(x, 2).tolist() for l, x in r["scales"]["test"].items()} for r in R})
print("\n1. Directions (median over patches)")
for m in ("CAP", "PROBE", "RA-N", "RA-M", "RA-J"):
    V = np.array([np.array(p["dirs"][m])[:, 0] ** 2 for p in J]); print(f"   {m:5s} squared weight: normals {np.median(V[:, :2].sum(1)):.3f}  albedo {np.median(V[:, 2:5].sum(1)):.3f}  roughness {np.median(V[:, 5]):.3f}  metallic {np.median(V[:, 6]):.3f} | patches with normals 10-90%: {int(((V[:, :2].sum(1) > .1) & (V[:, :2].sum(1) < .9)).sum())}/{len(J)}")
q = {m: np.array([p["q"][m][0] for p in J]) for m in ("RA-N", "RA-M", "RA-J")}
print("   predicted relighting/capture ratio sqrt(q1): " + "  ".join(f"{m} {np.median(np.sqrt(v)):.2f}" for m, v in q.items()), "| joint over the better block: median %.3f" % np.median(np.sqrt(q["RA-J"] / np.maximum(q["RA-N"], q["RA-M"]))))
print("\n2. Rendered / predicted RMS change, median over patches (+ sign | - sign), capture then probe light")
C = pd.DataFrame([[p["object"], p["patch"], *c] for p in J for c in p["deriv"]], columns=["o", "p", "m", "s", "r", "pc", "c", "pp", "pr"])
for m in ("CAP", "PROBE", "RA-N", "RA-M", "RA-J"):
    f = lambda a, b: "  ".join(f"r{r}: " + " | ".join(f"{np.median(x[a]/x[b]):.2f}" for s in (1, -1) for x in [C[(C.m == m) & (C.s == s) & (C.r == r) & (C[b] > 1e-9)]]) for r in (.001, .0125, .05, .2)); print(f"   {m:5s} capture {f('c', 'pc')}\n         probe   {f('pr', 'pp')}")
print("\n3. Search sanity (fit error must not rise as the space grows)")
F = lambda m, k, t=TAU: d[(d.method == m) & (d.k == k) & (d.tau == t)].groupby(KEY).fit_obj.mean()
print("   k=2 worse than k=1:", {m: int((F(m, 2) > F(m, 1) * 1.0005).sum()) for m in M[1:]}, "| ORACLE7 worse than any restricted:", int(sum((F("ORACLE7", 7) > F(m, k) * 1.0001).sum() for m in M for k in (1, 2))), "| tolerance or radius violations:", int(((d.tau > 0) & (d.capture_change > d.tau * 1.0001)).sum()), int((d.step > .2001).sum()))
ALL = [(m, k) for k in (1, 2) for m in M] + [("ORACLE7", 7)]
for s in SC:
    print(f"\n4. {s}: {sum(p['object']==s for p in J)} patches, tolerance {TAU}. Baseline RMSE under test light, mean: " + " ".join(f"{l} {np.mean([p['base']['test_'+l] for p in J if p['object']==s]):.4f}" for l in ("envmap6", "envmap12")) + f" | against photographs {np.mean([p['photo_base'] for p in J if p['object']==s]):.4f}")
    print("   method     k | gain % test: both  ->env12  ->env6  median | fit-light gain % | patches worse % | capture change x1000 | photo error change x1000 | step | zero% radius% tol% clipped%")
    for m, k in ALL + [("ORACLE7-free", 7)]:
        x = d[(d.object == s) & (d.method == m) & (d.k == k) & (d.tau == (0 if m.endswith("free") else TAU))]; y = x.groupby(["patch", "fit_light"])[["gain", "gain_same"]].mean(); e = y.gain.groupby(level=1).mean()
        print(f"   {m:12s} {k} | {100*y.gain.mean():6.2f} {100*e['envmap6']:6.2f} {100*e['envmap12']:6.2f} {100*y.gain.groupby(level=0).mean().median():6.2f} | {100*y.gain_same.mean():6.2f} | {100*x.worse.mean():3.0f} | {1000*x.capture_change.mean():6.2f} | {1000*x.photo_delta.mean():+6.2f} | {x.step.mean():.3f} | {100*x.zero.mean():3.0f} {100*x.at_radius.mean():3.0f} {100*x.at_tol.mean():3.0f} {100*(x.clipped>.05).mean():3.0f}")
if len(SC) == 4:
    for tau in (.005, .01, .02):
        print(f"\n5. Equal-object summary, tolerance {tau}{' (PRIMARY)' if tau==TAU else ' (sensitivity)'}: test gain % [95% patch bootstrap] | per object | pooled-error gain % | fit-light gain %")
        for m, k in ALL:
            g = table(m, k, tau); o = obj(g); l, h = ci(g); x = d[(d.method == m) & (d.k == k) & (d.tau == tau)]
            po = np.mean([1 - np.sqrt((y.test ** 2).mean() / (y.base_test ** 2).mean()) for _, y in x.groupby("object")]); print(f"   {m:8s} {k} {100*o.mean():6.2f} [{100*l:.2f}, {100*h:.2f}] | " + " ".join(f"{100*v:6.2f}" for v in o) + f" | {100*po:6.2f} | {100*obj(table(m, k, tau, 'gain_same')).mean():6.2f}")
        for k in (1, 2):
            W = {}
            for a, b in (("RA-J", "RA-N"), ("RA-J", "RA-M"), ("RA-J", "CAP"), ("RA-J", "PROBE"), ("RA-J", "RAND"), ("RA-N", "CAP"), ("RA-M", "CAP"), ("RA-M", "RA-N"), ("RA-N", "RA-M")): W[a, b], t = compare(table(a, k, tau), table(b, k, tau)); print(f"   k={k} {a:4s} - {b:5s} {t}")
            o7 = obj(table("ORACLE7", 7, tau)).mean()
            v = ("1 little to gain" if o7 < .05 else "2 proceed to learned refiner" if W["RA-J", "RA-N"] and W["RA-J", "RA-M"] and W["RA-J", "CAP"] else "3 shading-normal method" if W["RA-N", "CAP"] and not W["RA-J", "RA-N"] else
                 "4 material-only" if W["RA-M", "CAP"] and W["RA-M", "RA-N"] and not W["RA-J", "RA-M"] else "5 inconclusive"); print(f"   ==> k={k} decision: {v}   (ORACLE7 gain {100*o7:.2f}%)")
    g = table("ORACLE7-free", 7, 0.); print(f"\n6. ORACLE7-free (no capture tolerance): test gain {100*obj(g).mean():.2f}% | per object " + " ".join(f"{100*v:.2f}" for v in obj(g)) + f" | fit-light gain {100*obj(table('ORACLE7-free', 7, 0., 'gain_same')).mean():.2f}% | capture change x1000 {1000*obj(table('ORACLE7-free', 7, 0., 'capture_change')).mean():.1f} | photo error change x1000 {1000*obj(table('ORACLE7-free', 7, 0., 'photo_delta')).mean():+.1f}")

"""Phase 7 tables and decision. usage: light7_analyze.py [output csv]   Needs numpy and pandas only. Written before the full run finished."""
import json, sys
import numpy as np, pandas as pd

D = "/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase7/"; OBJ = ["hotdog", "air_baloons", "chair", "jugs"]; OTHER = {"envmap12": ("C", "envmap6"), "envmap6": ("C", "envmap12"), "C": ("envmap6", "envmap12")}; UNSEEN = ["envmap12", "envmap6"]; M = ["ONE", "ONE-32", "TWO", "TWO-EQ", "ALL3"]
runs = {s: json.load(open(f"{D}{s}.json")) for s in OBJ}; raw = pd.DataFrame([r for s in OBJ for r in runs[s]["rows"]])
if len(sys.argv) > 1: raw.to_csv(sys.argv[1], index=False, float_format="%.6g")
ix = raw.set_index(["scene", "patch", "tau", "cond"])


def table(tau, score, held):
    """Per patch gain of every condition on one held-out light (percent)."""
    a, b = OTHER[held]; names = {"ONE": [f"one16|{a}", f"one16|{b}"], "ONE-32": [f"one32|{a}", f"one32|{b}"], "TWO": [f"two|{a}|{b}"], "TWO-EQ": [f"eq1|{a}|{b}", f"eq2|{a}|{b}"], "ALL3": ["all3"], f"only {a}": [f"one16|{a}"], f"only {b}": [f"one16|{b}"]}
    s = ix[f"{score}|{held}"].unstack("cond").xs(tau, level="tau") * 100; return pd.DataFrame({k: s[v].mean(axis=1, skipna=False) if set(v) <= set(s) else np.nan for k, v in names.items()})


obj_mean = lambda d: d.groupby("scene").mean().reindex(OBJ); eq = lambda d: obj_mean(d).mean()
def boot(x, n=10000, seed=0):
    r = np.random.default_rng(seed); g = [v.dropna().to_numpy() for _, v in x.groupby("scene")]; q = np.mean([v[r.integers(0, len(v), (n, len(v)))].mean(1) for v in g], 0); return np.percentile(q, [2.5, 97.5])
def folds(tau=.005, score="fit", lights=UNSEEN): return [table(tau, score, h)[M] for h in lights]
def avg(T): return sum(T) / len(T)


print("patches", {s: f"{sum(p['included'] for p in runs[s]['patches'])} of {len(runs[s]['patches'])}, half-split {sum(p['included'] and p['half'] for p in runs[s]['patches'])}" for s in OBJ}); print("file-only exposure factors", {s: {l: np.round(v, 2).tolist() for l, v in runs[s]["file_scale"].items() if l != "C"} for s in OBJ}); print("official (test-image) factors", {s: {l: np.round(v, 2).tolist() for l, v in runs[s]["official_scale"]["fit"].items()} for s in OBJ})
T = folds(); A = avg(T); pd.options.display.float_format = "{:.2f}".format; pd.options.display.width = 200
print("\nPRIMARY: reduction in linear RGB RMS under the held-out light, fit cameras, tolerance 0.005 (%)"); print(obj_mean(A).assign(patches=A.groupby("scene").size()).to_string()); print("equal-object", eq(A).round(2).to_dict())
for k in M: b = boot(A[k]); o = obj_mean(A)[k]; print(f"  {k:7s} {eq(A)[k]:6.2f} [{b[0]:.2f}, {b[1]:.2f}]  leave-one-object-out {min((o.sum()-x)/3 for x in o):.2f} to {max((o.sum()-x)/3 for x in o):.2f}  patches made worse {100*(A[k]<0).mean():.0f}%")
for h, t in zip(UNSEEN, T): print(f"\nheld-out {h}"); print(obj_mean(table(.005, 'fit', h)).to_string()); print("equal-object", eq(table(.005, "fit", h)).round(2).to_dict())


def compare(x, y, tau=.005, score="fit"):
    t = folds(tau, score); d = [q[x] - q[y] for q in t]; a = avg(d); o = obj_mean(a.to_frame("d"))["d"]; f = [obj_mean(q.to_frame("d"))["d"].mean() for q in d]; b = boot(a); ok = o.mean() >= 2 and min(f) > 0 and (o > 0).sum() >= 3
    print(f"  {x} - {y}: {o.mean():6.2f} points [{b[0]:.2f}, {b[1]:.2f}] | folds {f[0]:.2f}, {f[1]:.2f} | objects {o.round(2).to_dict()} | pre-set test {'PASS' if ok else 'fail'}"); return ok


print("\nPAIRED DIFFERENCES"); two = compare("TWO", "ONE"); compare("TWO", "ONE-32"); div = compare("TWO-EQ", "ONE")
print("\nSECONDARY (equal-object means, %)")
for n, kw in [("new cameras", dict(score="new")), ("official alignment", dict(score="fit_off")), ("official alignment, new cameras", dict(score="new_off")), ("tolerance 0.02", dict(tau=.02)), ("tolerance 0.02, official alignment", dict(tau=.02, score="fit_off")), ("held-out C (not unseen)", dict(lights=["C"]))]: print(f"  {n:38s}", eq(avg(folds(**kw))).round(2).to_dict())
r = raw[raw.cond.str.startswith(("one16", "two", "eq")) & (raw.cond != "two|envmap6|envmap12")]; kind = r.cond.str.split("|").str[0].str[:3]
print("\nAchieved capture RMS, step, zero solutions, own fitting-light gain"); print(r.groupby([r.tau, kind]).agg(capture_median=("capture", "median"), capture_max=("capture", "max"), step_median=("step", "median"), step_max=("step", "max"), zero=("step", lambda v: (v < 1e-6).mean()), fit_gain=("fit_gain", lambda v: 100 * v.mean())).to_string(float_format="{:.4f}".format))
g = eq(A)["TWO"]; go = eq(avg(folds(score="fit_off")))["TWO"]
print("\nDECISION\n  two lights help:", two, "| lighting diversity at equal image count helps:", div, f"\n  TWO gain {g:.2f}% ->", "below 5%: CLOSE the patch-refinement experiment" if g < 5 else f"clears 5%: run the block comparison (official alignment {go:.2f}%" + (", so mostly an object-wide colour correction)" if go < 5 else ")"))

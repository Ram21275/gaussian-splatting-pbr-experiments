"""Experiment 0B report: lambda selection (val, seed-mean), decision (test), paired shape-grouped bootstrap,
per-seed contrasts, curves, collapse/retrieval/cost tables, qualitative cross-decoding panels.
  python -m gsm.exp0b_report --protocol black|grey
"""
import argparse, json, os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M_MAIN = ["normal_deg", "depth_mae", "albedo_mae", "rough_mae"]
M_ALL = M_MAIN + ["metal_mae"]
KDEC = 16
NB = 2000
C1c, C2c, C3c = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def wmean(df, m):
    return float((df[m] * df.n_rows).sum() / df.n_rows.sum())


def sel(df, split, variant, k, lam, path, seed=None):
    q = df[(df.split == split) & (df.variant == variant) & (df.k == k) & (np.isclose(df.lam, lam)) & (df.path == path)]
    return q if seed is None else q[q.seed == seed]


def obj_seedmean(q):
    """per-object metric averaged over seeds (n_rows identical across seeds)"""
    return q.groupby(["object", "shape"]).agg({**{m: "mean" for m in M_ALL}, "n_rows": "first"}).reset_index()


def paired_boot(a, b, metrics, gen, rel=True):
    """a,b: per-object frames (same objects). Shape-grouped bootstrap of row-weighted (a-b)/b."""
    a = a.sort_values("object").reset_index(drop=True); b = b.sort_values("object").reset_index(drop=True)
    assert (a.object.values == b.object.values).all()
    shapes = a["shape"].values; us = np.unique(shapes)
    w = a.n_rows.values.astype(float)
    idx_by_shape = {s: np.nonzero(shapes == s)[0] for s in us}
    out = {}
    for m in metrics:
        A, B = a[m].values, b[m].values
        pt = (A * w).sum() / w.sum(), (B * w).sum() / w.sum()
        reps = []
        for _ in range(NB):
            pick = gen.choice(us, len(us))
            ii = np.concatenate([idx_by_shape[s] for s in pick])
            ma, mb = (A[ii] * w[ii]).sum() / w[ii].sum(), (B[ii] * w[ii]).sum() / w[ii].sum()
            reps.append((ma - mb) / mb if rel else ma - mb)
        d = (pt[0] - pt[1]) / pt[1] if rel else pt[0] - pt[1]
        out[m] = dict(a=pt[0], b=pt[1], diff=d, ci=[float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))])
    return out


def per_seed_rel(df, split, A, B, metrics):
    res = {}
    for s in sorted(df.seed[df.seed >= 0].unique()):
        a = sel(df, split, *A, seed=s); b = sel(df, split, *B, seed=s) if B[0] != "mean_predictor" else \
            df[(df.split == split) & (df.variant == "mean_predictor")]
        res[int(s)] = {m: (wmean(a, m) - wmean(b, m)) / wmean(b, m) for m in metrics}
    return res


def cross_metric_frame(df, split, variant, k, lam, path):
    """cross path: geometry metrics come from D_geo(z_m), material metrics from D_mat(z_g) (both stored in 'cross')"""
    return obj_seedmean(sel(df, split, variant, k, lam, path))


def select_lambda(df, variant, cross_path):
    c1n = obj_seedmean(sel(df, "val", "C1", KDEC, 0.0, "native")); c1x = obj_seedmean(sel(df, "val", "C1", KDEC, 0.0, "cross"))
    table = []
    for lam in sorted(df[(df.variant == variant)].lam.unique()):
        n = obj_seedmean(sel(df, "val", variant, KDEC, lam, "native")); x = obj_seedmean(sel(df, "val", variant, KDEC, lam, cross_path))
        nat = {m: (wmean(n, m) - wmean(c1n, m)) / wmean(c1n, m) for m in M_MAIN}
        imp = np.mean([(wmean(c1x, m) - wmean(x, m)) / wmean(c1x, m) for m in ["normal_deg", "albedo_mae", "rough_mae"]])
        table.append(dict(lam=float(lam), native_rel_vs_C1=nat, cross_improvement_vs_C1=float(imp),
                          eligible=bool(all(v <= 0.05 for v in nat.values()))))
    elig = [t for t in table if t["eligible"]]
    chosen = (sorted(elig, key=lambda t: (-round(t["cross_improvement_vs_C1"], 6), t["lam"]))[0]["lam"] if elig else None)
    return chosen, table


def retrieval_boot(runs, name_prefix, split, gen):
    hits = [np.array(r[f"stats_{split}"]["retrieval"]["hit_same"]) for r in runs if r["name"].startswith(name_prefix)]
    hits_all = [np.array(r[f"stats_{split}"]["retrieval"]["hit_all"]) for r in runs if r["name"].startswith(name_prefix)]
    return np.mean(hits, 0), np.mean(hits_all, 0), [float(h.mean()) for h in hits]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--protocol", default="black"); a = ap.parse_args()
    out = f"outputs/exp0b/{a.protocol}"
    df = pd.read_csv(f"{out}/per_object.csv"); runs = json.load(open(f"{out}/runs.json"))["runs"]
    gen = np.random.default_rng(13)
    R = dict(protocol=a.protocol, k_decision=KDEC)
    lam2, t2 = select_lambda(df, "C2", "cross"); lam4, t4 = select_lambda(df, "C4", "cross_sharedonly")
    R["selection_val"] = dict(C2=dict(chosen=lam2, table=t2), C4=dict(chosen=lam4, table=t4))
    lam5 = lam2 if lam2 is not None else 1.0
    meanp = lambda sp: df[(df.split == sp) & (df.variant == "mean_predictor")][["object", "shape", "n_rows"] + M_ALL]

    def verdict(variant, lam, cross_path, split="test"):
        if lam is None:
            return dict(variant=variant, lam=None, note="no lambda met the +5% native constraint on val -> fails condition 2")
        k = KDEC; v = {}
        nat = obj_seedmean(sel(df, split, variant, k, lam, "native")); crs = obj_seedmean(sel(df, split, variant, k, lam, cross_path))
        c1n = obj_seedmean(sel(df, split, "C1", k, 0.0, "native")); c1x = obj_seedmean(sel(df, split, "C1", k, 0.0, "cross"))
        c6x = obj_seedmean(sel(df, split, "C6", k, 0.0, "cross")); c3 = obj_seedmean(sel(df, split, "C3", k, 0.0, "joint"))
        c5x = obj_seedmean(sel(df, split, "C5", k, lam5, "cross")); mp = meanp(split)
        key3 = ["normal_deg", "albedo_mae", "rough_mae"]
        v["cross_vs_C1"] = paired_boot(crs, c1x, M_ALL, gen)
        v["cross_vs_mean"] = paired_boot(crs, mp, M_ALL, gen)
        v["cross_frac_of_C6_ceiling"] = {m: float((wmean(mp, m) - wmean(crs, m)) / (wmean(mp, m) - wmean(c6x, m))) for m in M_ALL}
        v["native_vs_C1"] = paired_boot(nat, c1n, M_ALL, gen)
        v["native_vs_C3joint"] = paired_boot(nat, c3, M_ALL, gen)
        v["C5cross_vs_cross"] = paired_boot(c5x, crs, M_ALL, gen)
        v["per_seed_native_vs_C1"] = per_seed_rel(df, split, (variant, k, lam, "native"), ("C1", k, 0.0, "native"), M_MAIN)
        v["per_seed_cross_vs_C1"] = per_seed_rel(df, split, (variant, k, lam, cross_path), ("C1", k, 0.0, "cross"), key3)
        cond1 = all(v["cross_vs_C1"][m]["ci"][1] < 0 and v["cross_vs_mean"][m]["ci"][1] < 0 for m in key3)
        cond2 = all(v["native_vs_C1"][m]["ci"][1] <= 0.05 for m in M_MAIN)
        name = f"{variant}_k{k}_lam{lam}_s"
        st = [r[f"stats_{split}"] for r in runs if r["name"].startswith(name)]
        san = dict(eff_rank_g=float(np.mean([s["z_g"]["eff_rank"] for s in st])), eff_rank_m=float(np.mean([s["z_m"]["eff_rank"] for s in st])),
                   frac_low_var_g=float(np.mean([s["z_g"]["frac_low_var"] for s in st])), frac_low_var_m=float(np.mean([s["z_m"]["frac_low_var"] for s in st])))
        hs, ha, per_seed_same = retrieval_boot(runs, name, split, gen)
        objs = sel(df, split, variant, k, lam, "native", seed=0).sort_values("object")
        shapes = objs["shape"].values; us = np.unique(shapes)
        reps = [np.mean(np.concatenate([hs[shapes == s_] for s_ in gen.choice(us, len(us))])) for _ in range(NB)]
        san["same_shape_R1"] = float(hs.mean()); san["same_shape_R1_ci"] = [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]
        san["same_shape_R1_per_seed"] = per_seed_same; san["all_R1"] = float(ha.mean())
        cond3 = san["eff_rank_g"] >= k / 2 and san["eff_rank_m"] >= k / 2 and san["frac_low_var_g"] <= .1 and san["frac_low_var_m"] <= .1 \
            and san["same_shape_R1_ci"][0] > 1 / 3
        cond4 = sum(v["C5cross_vs_cross"][m]["ci"][0] > 0 for m in key3) >= 2
        v["collapse"] = san
        v["conditions"] = dict(transfer=cond1, no_recon_loss=cond2, no_collapse=cond3, correspondence_matters=cond4)
        v["variant"], v["lam"], v["cross_path"], v["c5_lam"] = variant, lam, cross_path, lam5
        return v
    R["verdict_C2_test"] = verdict("C2", lam2, "cross")
    R["verdict_C4_test"] = verdict("C4", lam4, "cross_sharedonly")
    R["verdict_C2_val"] = verdict("C2", lam2, "cross", split="val")
    c2 = R["verdict_C2_test"].get("conditions", {}); c4 = R["verdict_C4_test"].get("conditions", {})
    if c2 and all(c2.values()):
        R["decision"] = "learned compatibility SUPPORTED (full-code alignment, C2)"
    elif c4 and all(c4.values()) and (not c2 or not (c2.get("no_recon_loss") and c2.get("no_collapse"))):
        R["decision"] = "PARTIAL SHARING supported (shared+private, C4)"
    else:
        R["decision"] = "learned compatibility NOT supported under the pre-registered rule"
    # summary tables (seed mean ± sd, val and test, all k)
    def summ(split):
        rows = []
        g = df[(df.split == split) & (df.variant != "mean_predictor")]
        for (v, k, lam, path), q in g.groupby(["variant", "k", "lam", "path"]):
            per_seed = [{m: wmean(qs, m) for m in M_ALL} for _, qs in q.groupby("seed")]
            rows.append(dict(variant=v, k=k, lam=lam, path=path, **{m: np.mean([p[m] for p in per_seed]) for m in M_ALL},
                             **{m + "_sd": np.std([p[m] for p in per_seed]) for m in M_ALL}))
        mp = meanp(split); rows.append(dict(variant="mean_predictor", k=0, lam=0, path="mean", **{m: wmean(mp, m) for m in M_ALL}))
        return pd.DataFrame(rows)
    S = {sp: summ(sp) for sp in ["val", "test"]}
    for sp, s in S.items():
        s.to_csv(f"{out}/summary_{sp}.csv", index=False)
    # cost table
    cost = pd.DataFrame([dict(kind=r["kind"], k=r["k"], params=r["params"], heads_ms_median=r["heads_ms_median"],
                              heads_ms_p95=r["heads_ms_p95"], train_s=r["train_seconds"]) for r in runs]).groupby(["kind", "k"]).mean().reset_index()
    cost.to_csv(f"{out}/cost.csv", index=False)
    json.dump(R, open(f"{out}/decision.json", "w"), indent=1, default=float)
    curves(df, S["val"], out, lam2, lam4)
    write_md(R, S, cost, out)
    print(R["decision"]); print(json.dumps({k: v.get("conditions") for k, v in R.items() if k.startswith("verdict")}, indent=1))


def curves(df, s, out, lam2, lam4):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
    mets = [("normal_deg", "normal error (deg)"), ("albedo_mae", "albedo MAE"), ("rough_mae", "roughness MAE")]
    for c, (m, lab) in enumerate(mets):
        ax = axs[0, c]
        for v, col in [("C2", C2c), ("C4", C3c)]:
            for path, ls in ([("native", "-"), ("cross", "--")] if v == "C2" else [("native", "-"), ("cross_sharedonly", "--")]):
                q = s[(s.variant == v) & (s.k == KDEC) & (s.path == path)].sort_values("lam")
                ax.errorbar(q.lam, q[m], yerr=q[m + "_sd"], color=col, ls=ls, marker="o", ms=4, capsize=2, label=f"{v} {path}")
        for v, path, ls in [("C1", "native", "-"), ("C1", "cross", "--")]:
            y = s[(s.variant == v) & (s.k == KDEC) & (s.path == path)][m].values[0]; ax.axhline(y, color=C1c, ls=ls, lw=1.2, label=f"C1 {path}")
        y = s[(s.variant == "C3") & (s.k == KDEC)][m].values[0]; ax.axhline(y, color=INK, ls=":", lw=1, label="C3 joint")
        y = s[s.variant == "mean_predictor"][m].values[0]; ax.axhline(y, color=INK2, ls="-.", lw=1, label="mean predictor")
        ax.set_xscale("log"); ax.set_xlabel("alignment weight λ"); ax.set_title(f"{lab} vs λ (k={KDEC}, val)", fontsize=9)
        ax = axs[1, c]
        for v, lam, path, col, ls in [("C1", 0.0, "native", C1c, "-"), ("C1", 0.0, "cross", C1c, "--"), ("C2", lam2 or 1.0, "native", C2c, "-"),
                                      ("C2", lam2 or 1.0, "cross", C2c, "--"), ("C3", 0.0, "joint", INK, ":"), ("C6", 0.0, "cross", INK2, "--")]:
            q = s[(s.variant == v) & (np.isclose(s.lam, lam)) & (s.path == path)].sort_values("k")
            ax.errorbar(q.k, q[m], yerr=q[m + "_sd"], color=col, ls=ls, marker="o", ms=4, capsize=2, label=f"{v} {path}")
        ax.set_xscale("log", base=2); ax.set_xticks([8, 16, 32]); ax.set_xticklabels([8, 16, 32]); ax.set_xlabel("latent k")
        ax.set_title(f"{lab} vs k (val; C2 at selected λ)", fontsize=9)
    axs[0, 0].legend(fontsize=6, ncol=2); axs[1, 0].legend(fontsize=6, ncol=2)
    fig.suptitle("Experiment 0B: reconstruction vs alignment strength and latent capacity (mean ± sd over 3 seeds). Dashed = cross-decoding",
                 fontsize=10); fig.tight_layout(); fig.savefig(f"{out}/curves_val.png"); plt.close(fig)


def fmt(d, pct=True):
    f = (lambda x: f"{100 * x:+.1f}%") if pct else (lambda x: f"{x:.4f}")
    return f"{f(d['diff'])} [{f(d['ci'][0])}, {f(d['ci'][1])}]"


def write_md(R, S, cost, out):
    L = [f"# Experiment 0B results (protocol {R['protocol']})", "",
         "Pre-registration: `experiments/meeting/EXP0B_PLAN.md` (including revision R1). λ is selected on val (seed means); every condition is judged on **test**.",
         "Paired relative differences carry 95% shape-grouped bootstrap CIs (2,000 replicates; every material draw and regime of a shape resampled together). Values are the mean of 3 training seeds.", "",
         f"## Decision: **{R['decision']}**", ""]
    for key in ["verdict_C2_test", "verdict_C4_test"]:
        v = R[key]
        L += [f"### {key} (λ = {v.get('lam')}, cross path = {v.get('cross_path')})", ""]
        if "conditions" not in v:
            L += [v.get("note", ""), ""]; continue
        L += ["Conditions: " + ", ".join(f"{k}={'PASS' if x else 'FAIL'}" for k, x in v["conditions"].items()), "",
              "| contrast | normal° | depth | albedo | roughness | metallic* |", "|---|---|---|---|---|---|"]
        for c in ["cross_vs_C1", "cross_vs_mean", "native_vs_C1", "native_vs_C3joint", "C5cross_vs_cross"]:
            L += [f"| {c} | " + " | ".join(fmt(v[c][m]) for m in M_ALL) + " |"]
        L += ["| cross: fraction of C6 all-paths ceiling | " + " | ".join(f"{v['cross_frac_of_C6_ceiling'][m]:.2f}" for m in M_ALL) + " |", ""]
        L += ["Per-seed relative differences (native vs C1): " + json.dumps({s: {m: round(100 * x, 1) for m, x in d.items()} for s, d in v["per_seed_native_vs_C1"].items()}),
              "", "Per-seed relative differences (cross vs C1): " + json.dumps({s: {m: round(100 * x, 1) for m, x in d.items()} for s, d in v["per_seed_cross_vs_C1"].items()}),
              "", "Collapse / retrieval: " + json.dumps(v["collapse"]), ""]
    L += ["## λ selection on val (k = 16)", "", "```", json.dumps(R["selection_val"], indent=1), "```", "",
          "## Seed-mean (± sd) errors, test, k = 16", "", "| variant | λ | path | normal° | depth | albedo | roughness | metallic* |", "|---|---|---|---|---|---|---|---|"]
    s = S["test"]
    for _, r in s[(s.k == KDEC) | (s.variant == "mean_predictor")].iterrows():
        L += [f"| {r.variant} | {r.lam} | {r.path} | " + " | ".join(
            f"{r[m]:.4f}" + (f"±{r[m + '_sd']:.4f}" if (m + '_sd') in r and not pd.isna(r.get(m + '_sd')) else "") for m in M_ALL) + " |"]
    L += ["", "\\*Metallic is reported separately: the Marigold-IID metallic channel is not recovered (Exp 0, Amendment 2, part 3).", "",
          "## Cost (mean over seeds)", "", cost.to_markdown(index=False), "",
          "Head latency is the encoders plus decoders on 4,096 patches (GPU, median/p95 over 50 runs). End-to-end per object is dominated by the two frozen Marigold passes on 3 views (about 0.3 s per model on the Ada at 512 px, 1 step); see the Exp 0 extraction logs.", "",
          "Learned compatibility, if supported, is **not** evidence that the frozen native feature spaces were originally identical.", ""]
    open(f"{out}/RESULTS.md", "w").write("\n".join(L))


if __name__ == "__main__":
    main()

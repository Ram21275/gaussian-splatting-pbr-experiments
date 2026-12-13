"""search.py <scene> --out <dir> --rounds R [--C 262144 --M 16384 --S 8 --seed 0] [--smoke]
Exchange search over NanoGS merge assignments (protocol_assign.md section 3). Trees, group sizes, K, pruning mask and source
attributes are fixed; a move exchanges two kNN-adjacent kept splats between different groups and recomputes both chains with the
official operator. Objective: Stage 1 image loss (0.8 L1 + 0.2 (1 - fused SSIM)) vs cached dense renders, mean over all training
cameras. Resumable: <out>/state.npz after every round (assignment + log). At the end: full official replay of the final
assignment, export, reload (K check) and a fresh-render objective check. Writes <out>/result.json and <out>/point_cloud.ply."""
import sys, os, json, time, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alib import *
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('--out', required=True); ap.add_argument('--rounds', type=int, required=True)
ap.add_argument('--C', type=int, default=262144); ap.add_argument('--M', type=int, default=16384); ap.add_argument('--S', type=int, default=8)
ap.add_argument('--kc', type=int, default=8); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--smoke', action='store_true')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
CONFIG = dict(scene=a.scene, rounds=a.rounds, C=a.C, M=a.M, S=a.S, kc=a.kc, seed=a.seed)
import torch
s1 = s1_cpu_images(); from gaussian_renderer import render; from fused_ssim import fused_ssim
t_start = time.time()

# ---------------- tree, leaves, kNN candidate pairs
D = f'{AROOT}/{a.scene}'; T = load_tree(f'{D}/tree.npz'); hdr, leaf = leaves(a.scene, T); tr = Tree(T, leaf)
orig_group = tr.slot_row.copy()                                          # identity assignment: member m sits in slot m
kp = f'{D}/knn_pairs_k{a.kc}.npy'
if not os.path.exists(kp):
    from scipy.spatial import cKDTree
    _, nb = cKDTree(leaf['mu']).query(leaf['mu'], k=a.kc + 1, workers=-1)
    u = np.repeat(np.arange(tr.L), a.kc); v = nb[:, 1:].reshape(-1); m = u != v
    e = np.unique(np.stack([np.minimum(u[m], v[m]), np.maximum(u[m], v[m])], 1), axis=0).astype(np.int64); np.save(kp, e)
pairs = np.load(kp)

# ---------------- state (resume)
st = f'{a.out}/state.npz'; log = dict(config=CONFIG, rounds=[], measured_pairs=[])
if os.path.exists(st):
    z = np.load(st, allow_pickle=True); log = json.loads(str(z['log']))
    assert log['config'] == CONFIG, f"state from a different configuration: {log['config']}"
    tr.slot_member = z['slot_member']; tr.member_slot = np.empty_like(tr.slot_member); tr.member_slot[tr.slot_member] = np.arange(tr.L)
    print('resumed after round', len(log['rounds']), flush=True)
V = tr.replay(); Rc = to_raw(V)
if not log['rounds']:
    assert np.array_equal(Rc, read_raw(f'{D}/replay/point_cloud.ply')), 'start state differs from the verified replay'
def save_state():
    np.savez(st + '.tmp.npz', slot_member=tr.slot_member, log=json.dumps(log)); os.replace(st + '.tmp.npz', st)

# ---------------- GPU: training cameras, cached dense targets, model
sa, g, sc = s1.load_scene(a.scene); cams = sc.getTrainCameras(); BG = s1.BG
Tgt = torch.load(f'{S1}/runs/{a.scene}/dense_train_renders.pt').cuda(); assert len(Tgt) == len(cams)
R = torch.tensor(Rc, device='cuda'); torch.cuda.reset_peak_memory_stats()
def objective(Rt):
    set_model(g, Rt); tot = 0.0
    with torch.no_grad():
        for c, gt in zip(cams, Tgt):
            im = render(c, g, s1.PIPE, BG)['render']; gt = gt.float()
            tot += (0.8 * (im - gt).abs().mean() + 0.2 * (1 - fused_ssim(im[None], gt[None]))).item()
    return tot / len(cams)
def gradient(Rt):
    set_model(g, Rt, grad=True); tot = 0.0
    for c, gt in zip(cams, Tgt):
        im = render(c, g, s1.PIPE, BG)['render']; gt = gt.float()
        loss = (0.8 * (im - gt).abs().mean() + 0.2 * (1 - fused_ssim(im[None], gt[None]))) / len(cams); loss.backward(); tot += loss.item()
    return grad59(g), tot

def groups_of(members): return tr.slot_row[tr.member_slot[members]]
def eligible_groups():
    gu, gv = groups_of(pairs[:, 0]), groups_of(pairs[:, 1]); d = gu != gv
    return d, int(len(np.unique(np.concatenate([gu[d], gv[d]]))))
if not log['rounds']: log['eligible_groups_start'] = eligible_groups()[1]; log['K'] = tr.K; log['kept_splats'] = int(tr.L)

# ---------------- rounds
while len(log['rounds']) < a.rounds:
    r = len(log['rounds']); t0 = time.time()
    G, obj0 = gradient(R)
    elig, n_elig_groups = eligible_groups(); idx = np.nonzero(elig)[0]
    rng = np.random.default_rng(a.seed + r); cand = pairs[rng.choice(idx, min(a.C, len(idx)), replace=False)]
    u, v = cand[:, 0], cand[:, 1]; su, sv = tr.member_slot[u], tr.member_slot[v]
    _, rows, val = tr.chains(np.concatenate([su, sv]), np.concatenate([v, u]))        # side 1: v enters u's slot; side 2: u enters v's slot
    new = to_raw(val); n = len(cand)
    newt = torch.tensor(new, device='cuda'); rt = torch.tensor(rows, device='cuda'); old = R[rt]
    al = newt.clone(); flip = (al[:, 6:10] * old[:, 6:10]).sum(1) < 0; al[flip, 6:10] *= -1          # quaternion sign aligned for the linear score
    side = (G[rt] * (al - old)).sum(1); pred = (side[:n] + side[n:]).cpu().numpy()
    g1, g2 = rows[:n], rows[n:]
    used = np.zeros(tr.K, bool); pick = []
    for i in np.argsort(pred, kind='stable'):
        if pred[i] >= 0 or len(pick) >= a.M: break
        if used[g1[i]] or used[g2[i]]: continue
        used[g1[i]] = used[g2[i]] = True; pick.append(i)
    pick = np.array(pick, np.int64); chunks = [pick[k::a.S] for k in range(a.S)]
    def apply(sel):
        R2 = R.clone(); ii = torch.tensor(np.concatenate([sel, sel + n]), device='cuda'); R2[rt[ii]] = newt[ii]; return R2
    meas = [objective(apply(c)) if len(c) else obj0 for c in chunks]
    acc = [k for k in range(a.S) if len(chunks[k]) and meas[k] < obj0]
    best = min(acc, key=lambda k: meas[k]) if acc else None; joint = None; chosen = []
    if len(acc) > 1:
        joint = objective(apply(np.concatenate([chunks[k] for k in acc])))
        chosen = acc if (joint < obj0 and joint <= meas[best]) else [best]
    elif len(acc) == 1: chosen = acc
    sel = np.concatenate([chunks[k] for k in chosen]) if chosen else np.zeros(0, np.int64)
    obj_after = (joint if len(chosen) > 1 else meas[best]) if chosen else obj0
    if len(sel):
        rows_c, val_c = tr.commit(np.concatenate([su[sel], sv[sel]]), np.concatenate([v[sel], u[sel]]))
        newc = torch.tensor(to_raw(val_c), device='cuda'); assert torch.equal(newc, newt[np.concatenate([sel, sel + n])]), 'commit differs from the scored state'
        R[torch.tensor(rows_c, device='cuda')] = newc
    log['measured_pairs'].append((cand[pick, 0] * tr.L + cand[pick, 1]).tolist())
    changed = float((groups_of(np.arange(tr.L)) != orig_group).mean())
    log['rounds'].append(dict(round=r, obj_start=obj0, obj_after=obj_after, eligible_pairs=int(len(idx)), eligible_groups=n_elig_groups,
                              scored=int(n), predicted_negative=int((pred < 0).sum()), measured=int(len(pick)), chunk_sizes=[int(len(c)) for c in chunks],
                              chunk_obj=meas, joint_obj=joint, accepted_chunks=chosen, accepted=int(len(sel)), frac_changed=changed,
                              sec=time.time() - t0, peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9))
    save_state()
    print(f'round {r}: obj {obj0:.6f} -> {obj_after:.6f}  measured {len(pick)} accepted {len(sel)}  chunks {chosen}  changed {changed:.4f}  {time.time()-t0:.0f}s', flush=True)

# ---------------- export and checks
obj_loop = objective(R)
V = tr.replay(); Rf = to_raw(V); maxdiff_loop = float(np.abs(Rf - R.cpu().numpy()).max())
export(f'{a.out}/point_cloud.ply', hdr, V); back = read_raw(f'{a.out}/point_cloud.ply')
g_fresh = s1.GaussianModel(sa.sh_degree); g_fresh.load_ply(f'{a.out}/point_cloud.ply'); K_reload = int(g_fresh.get_xyz.shape[0])
g_keep = g; g = g_fresh
with torch.no_grad():
    tot = 0.0
    for c, gt in zip(cams, Tgt):
        im = render(c, g, s1.PIPE, BG)['render']; gt = gt.float(); tot += (0.8 * (im - gt).abs().mean() + 0.2 * (1 - fused_ssim(im[None], gt[None]))).item()
obj_fresh = tot / len(cams)
grp_now = groups_of(np.arange(tr.L)); sizes0 = np.bincount(orig_group, minlength=tr.K); sizes1 = np.bincount(grp_now, minlength=tr.K)
mp = np.unique(np.concatenate([np.array(x, np.int64) for x in log['measured_pairs']])) if log['measured_pairs'] else np.zeros(0)
res = dict(config=CONFIG, K=tr.K, K_reload=K_reload, kept_splats=int(tr.L), eligible_groups_start=log['eligible_groups_start'],
           rounds=len(log['rounds']), obj_identity=log['rounds'][0]['obj_start'] if log['rounds'] else obj_loop, obj_final_loop=obj_loop, obj_final_fresh_render=obj_fresh,
           obj_fresh_minus_loop=obj_fresh - obj_loop, maxdiff_replay_vs_loop=maxdiff_loop, reload_equals_replay=bool(np.array_equal(back, Rf)),
           scored_total=int(sum(x['scored'] for x in log['rounds'])), measured_total=int(sum(x['measured'] for x in log['rounds'])), measured_distinct=int(len(mp)),
           accepted_total=int(sum(x['accepted'] for x in log['rounds'])), frac_kept_changed_group=float((grp_now != orig_group).mean()),
           group_sizes_unchanged=bool(np.array_equal(sizes0, sizes1)), groups_touched=int((np.bincount(grp_now[grp_now != orig_group], minlength=tr.K) > 0).sum()),
           wall_s_this_session=time.time() - t_start, search_s_total=float(sum(x['sec'] for x in log['rounds'])),
           peak_mem_GB=max([x['peak_mem_GB'] for x in log['rounds']] + [torch.cuda.max_memory_allocated() / 1e9]))
if a.smoke:
    # an accepted move changes membership: compare with the original group of the first accepted pair of round 0
    acc0 = log['rounds'][0]['accepted'] if log['rounds'] else 0; res['smoke_round0_accepted'] = acc0
json.dump(dict(res, round_log=log['rounds']), open(f'{a.out}/result.json', 'w'), indent=1)
print(json.dumps(res, indent=1))

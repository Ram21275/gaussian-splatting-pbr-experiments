"""replay_check.py <scene>: protocol step 1. Instrumented official NanoGS run -> merge trees (assign/<scene>/tree.npz); replay with
the official operator -> assign/<scene>/replay/point_cloud.ply; checks K, stored parameters vs the cached official A_0.1 PLY,
held-out renders vs renders of the cached PLY, and held-out metrics vs Stage 1 eval_0.1.json 'A'. Writes assign/<scene>/replay.json."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alib import *
scene = sys.argv[1]; D = f'{AROOT}/{scene}'; os.makedirs(D, exist_ok=True)
A_ply = f'{S1}/runs/{scene}/A_0.1/point_cloud.ply'; out = {}
cpu_json = f'{D}/replay_cpu.json'
if not os.path.exists(cpu_json):
    t0 = time.time(); T, off, hdr = build_tree(scene); out['tree_build_s'] = time.time() - t0
    save_tree(T, f'{D}/tree.npz')
    cached = read_raw(A_ply); K = len(T['roots']); assert K == len(cached), (K, len(cached))
    inst = to_raw(dict(zip(KEYS, off)))
    tr = Tree(T, leaves(scene, T)[1]); t0 = time.time(); V = tr.replay(); out['replay_s'] = time.time() - t0
    rep = to_raw(V); export(f'{D}/replay/point_cloud.ply', hdr, V); back = read_raw(f'{D}/replay/point_cloud.ply')
    sizes = np.bincount(tr.slot_row, minlength=K)
    out.update(N0=int(T['N0']), K=K, L=int(T['L']), pruned=int(T['N0'] - T['L']), prune_threshold=float(T['threshold']), passes=len(T['npairs']), pairs_per_pass=T['npairs'].tolist(),
               group_size=dict(mean=float(sizes.mean()), max=int(sizes.max()), singletons=int((sizes == 1).sum())), depth_max=int(tr.anc.shape[1]),
               K_reload=len(back),
               maxdiff_instrumented_vs_cached=float(np.abs(inst - cached).max()), maxdiff_replay_vs_cached=float(np.abs(rep - cached).max()),
               maxdiff_reloaded_vs_cached=float(np.abs(back - cached).max()), identical_reloaded_vs_cached=bool(np.array_equal(back, cached)))
    rs = np.random.default_rng(0).choice(T['L'], 20000, replace=False)     # chain recompute == replay for identity exchanges
    _, rows, val = tr.chains(rs, tr.slot_member[rs]); out['maxdiff_chain_identity'] = float(np.abs(to_raw(val) - rep[rows]).max())
    json.dump(out, open(cpu_json, 'w'), indent=1)
out = json.load(open(cpu_json)); K = out['K']; print(out)
rep = read_raw(f'{D}/replay/point_cloud.ply')
# held-out renders
import torch; s1 = s1_cpu_images()
a, g, sc = s1.load_scene(scene, ply=A_ply); te = sc.getTestCameras()
ref = [s1.rend(g, c).cpu() for c in te]
a, g2, sc = s1.load_scene(scene, ply=f'{D}/replay/point_cloud.ply'); assert g2.get_xyz.shape[0] == K
out['max_pixel_diff_replay_vs_cached'] = float(max((s1.rend(g2, c).cpu() - r).abs().max().item() for c, r in zip(te, ref)))
g3 = set_model(s1.GaussianModel(a.sh_degree), torch.tensor(rep, device='cuda'))
out['set_model_equals_load_ply'] = bool(all(torch.equal(getattr(g2, n), getattr(g3, n)) for n in ('_xyz', '_scaling', '_rotation', '_opacity', '_features_dc', '_features_rest')))
m, per = s1.metrics(g2, te); A = json.load(open(f'{S1}/runs/{scene}/eval_0.1.json'))['A']
out.update(replay_psnr=m['psnr'], replay_lpips=m['lpips'], stage1_A_psnr=A['psnr'], stage1_A_lpips=A['lpips'],
           d_psnr=m['psnr'] - A['psnr'], d_lpips=m['lpips'] - A['lpips'])
out['pass'] = bool(out['K_reload'] == K and out['maxdiff_reloaded_vs_cached'] == 0 and abs(out['d_psnr']) <= 0.01 and abs(out['d_lpips']) <= 0.001
                   and out['max_pixel_diff_replay_vs_cached'] <= 1 / 255 and out['set_model_equals_load_ply'])
json.dump(dict(out, eval_per_cam=per), open(f'{D}/replay.json', 'w'), indent=1); print(json.dumps(out, indent=1))

"""smoke_check.py: verdicts for the smoke test under runs2/smoke. Exits non-zero if any check fails.
Checks: finite losses; resumed run == uninterrupted run (loss history and final weights); exact K in every prediction (predict.json,
PLY reload, eval.json); finite held-out metrics; production-batch step time and peak memory; 48-job grid cost estimate."""
import os, sys, json, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import R2, S1
from plyfile import PlyData
assert R2.endswith('runs2/smoke'), R2
bad = []
def ok(c, msg): print(('PASS ' if c else 'FAIL ') + msg); bad.append(msg) if not c else None

K_room = len(torch.load(f'{R2}/cache/room.pt', map_location='cpu', weights_only=False)['A'])
A_eval = json.load(open(f'{S1}/runs/room/eval_0.1.json'))['A']
print(f'room: K = {K_room}; merge-only A_K test PSNR {A_eval["psnr"]:.3f}, LPIPS {A_eval["lpips"]:.4f}\n')
timing = {}
for n in ('one1', 'iter4', 'flow1'):
    print(f'== {n}')
    ca = torch.load(f'{R2}/{n}/cont/ckpt.pt', map_location='cpu', weights_only=False)
    cb = torch.load(f'{R2}/{n}/res/ckpt.pt', map_location='cpu', weights_only=False)
    la, lb = np.array(ca['losses']), np.array(cb['losses'])
    ok(len(la) == 300 and np.isfinite(la).all() and np.isfinite(lb).all(), f'{n}: 300 finite losses (first {la[0]:.3f}, last-50 mean {la[-50:].mean():.3f})')
    ok(len(lb) == 300 and np.abs(la - lb).max() <= 1e-4 * max(1, np.abs(la).max()), f'{n}: resumed loss history matches uninterrupted run (max diff {np.abs(la - lb).max():.2e})')
    fa = torch.load(f'{R2}/{n}/cont/final.pt', map_location='cpu', weights_only=False)['net']; fb = torch.load(f'{R2}/{n}/res/final.pt', map_location='cpu', weights_only=False)['net']
    dw = max((fa[k] - fb[k]).abs().max().item() for k in fa)
    ok(dw <= 1e-4, f'{n}: resumed final weights match uninterrupted run (max diff {dw:.2e})')
    d = json.load(open(f'{R2}/{n}/cont/done.json')); timing[n] = (d['step_time_median'], d['peak_mem_GB_last_session'])
    print(f'   production batch {d["config"]["batch"]}: median step {d["step_time_median"]*1e3:.1f} ms, peak GPU memory {d["peak_mem_GB_last_session"]:.2f} GB')
    for pj in sorted(glob.glob(f'{R2}/pred/{n}/room/*/predict.json')):
        p = json.load(open(pj)); e = json.load(open(pj.replace('predict.json', 'eval.json'))); ply = pj.replace('predict.json', 'point_cloud.ply')
        kr = PlyData.read(ply)['vertex'].count
        ok(p['K'] == kr == e['n'] == K_room, f"{n}/{p['tag']}: K exact ({p['K']}, reload {kr}, rendered {e['n']}, expected {K_room})")
        ok(np.isfinite(e['psnr']) and np.isfinite(e['lpips']), f"{n}/{p['tag']}: room held-out PSNR {e['psnr']:.3f} (A {A_eval['psnr']:.3f}), LPIPS {e['lpips']:.4f}; inference {p['t_inference']:.2f}s")
    print()
d = json.load(open(f'{R2}/iter2_timing/done.json')); timing['iter2'] = (d['step_time_median'], d['peak_mem_GB_last_session'])
print(f'iter2: median step {d["step_time_median"]*1e3:.1f} ms, peak {d["peak_mem_GB_last_session"]:.2f} GB')
pe = {l.split()[1]: int(l.split()[2]) for l in open(f'{R2}/status') if l.startswith('predict_eval_sec')}
print('\n== 48-job grid estimate (20,000 steps per job; 12 jobs per family = 4 configs x 3 folds)')
tot = 0
for fam, key in (('one1', 'one1'), ('iter2', 'iter2'), ('iter4', 'iter4'), ('flow', 'flow1')):
    tr = timing[key][0] * 20000 * 12; pev = pe.get(key, pe.get('iter4')) * 12 * 2   # x2: bicycle/garden folds are ~4x larger than room
    tot += tr + pev; print(f'  {fam}: training {tr/3600:.2f} h, predict+eval ~{pev/3600:.2f} h')
print(f'  total ~{tot/3600:.1f} h sequential on the shared GPU (peak memory max {max(v[1] for v in timing.values()):.2f} GB, largest fold)')
print('\nALL CHECKS PASSED' if not bad else f'\n{len(bad)} CHECK(S) FAILED'); sys.exit(1 if bad else 0)

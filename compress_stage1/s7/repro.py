"""repro.py <scene> official|binned|fields
official: instrumented official loop with per-round snapshots; output must be byte-identical to the Stage 1 NanoGS A_0.1 PLY.
binned:   the binned greedy with the scorer disabled (no snapshots); every round's pairs and the output must match `official`.
fields:   for candidates in every round, the diagnostic replacement (moment_matching on the single pair, and apply_one / G_e)
          must equal the production merge_pairs row field by field (bitwise), and G_e must have exactly N - 1 splats."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlib as L

def dump(p, d): json.dump(d, open(p, 'w'), indent=1)

def main(scene, step):
    D = f'{L.AMP}/{scene}'; os.makedirs(D, exist_ok=True)
    if step == 'official':
        rec = L.run(scene, f'{D}/repro_official.ply', mode='official', snap_dir=f'{D}/snap')
        rec['stage1_sha'] = L.sha(L.official_ply(scene)); rec['identical_to_stage1'] = rec['out_sha'] == rec['stage1_sha']
        dump(f'{D}/repro_official.json', rec); print('identical to Stage 1:', rec['identical_to_stage1'])
    elif step == 'binned':
        rec = L.run(scene, f'{D}/repro_binned_off.ply', mode='binned', scorer=None)
        ref = json.load(open(f'{D}/repro_official.json'))
        rec['pairs_identical'] = [a['pairs_sha'] == b['pairs_sha'] for a, b in zip(rec['rounds'], ref['rounds'])] + \
                                 ([False] if len(rec['rounds']) != len(ref['rounds']) else [])
        rec['identical_to_official_run'] = rec['out_sha'] == ref['out_sha']; rec['identical_to_stage1'] = rec['out_sha'] == ref['stage1_sha']
        dump(f'{D}/repro_binned_off.json', rec); print('pairs identical', rec['pairs_identical'], 'output identical', rec['identical_to_stage1'])
    elif step == 'fields':
        ref = json.load(open(f'{D}/repro_official.json')); rng = np.random.default_rng(20261216); out = []
        for r in range(len(ref['rounds'])):
            S = L.load_round(scene, r); pairs = np.asarray(S['pairs']); N = S['mu'].shape[0]
            prod = L.merge_pairs(*[np.asarray(S[k]) for k in L.KEYS], pairs)                   # the production call of this round
            kept = N - 2 * len(pairs)
            for p in rng.choice(len(pairs), 4, replace=False):
                i, j = map(int, pairs[p]); m = L.merged(S, i, j); Ge = L.apply_one(S, i, j)
                row = {k: prod[n][kept + p] for n, k in enumerate(L.KEYS)}
                eq_mm = {k: bool(np.array_equal(m[k][0], row[k])) for k in L.KEYS}
                eq_ge = {k: bool(np.array_equal(Ge[k][-1], row[k])) for k in L.KEYS}
                keep = np.ones(N, bool); keep[[i, j]] = False
                eq_rest = all(np.array_equal(Ge[k][:-1], np.asarray(S[k])[keep]) for k in L.KEYS)
                out.append(dict(round=r, pair=[i, j], N=int(N), Ge_count=int(Ge['mu'].shape[0]), minus_one=int(Ge['mu'].shape[0]) == N - 1,
                                moment_matching_eq=eq_mm, apply_one_eq=eq_ge, others_unchanged=eq_rest))
            print(r, out[-1])
        ok = all(o['minus_one'] and all(o['moment_matching_eq'].values()) and all(o['apply_one_eq'].values()) and o['others_unchanged'] for o in out)
        dump(f'{D}/repro_fields.json', dict(all_ok=ok, checks=out)); print('all field checks pass:', ok)

if __name__ == '__main__': main(sys.argv[1], sys.argv[2])

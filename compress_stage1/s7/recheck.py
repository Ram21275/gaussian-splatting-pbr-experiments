# Deviation D-full-1: the first eval run compared plyfile's dtype string against 'float', but plyfile reports 'f4',
# so all_float32 was False for every file (including the official one). Recompute only the file-check fields with the
# corrected check; scores in eval.json are untouched.
import os, sys, json
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import mlib as L
from eval_full import check_file, ARMS
for s in ('bicycle', 'garden', 'room'):
    p = f'{L.AMP}/{s}/full/eval.json'; E = json.load(open(p))
    K = json.load(open(f'{L.S1}/runs/{s}/A_0.1/merge.json'))['K_target']; ref = L.official_ply(s)
    for a in ARMS:
        f = f'{L.AMP}/{s}/full/{a}/point_cloud.ply'; c = check_file(f, ref, K); c['sha'] = L.sha(f)
        assert c['sha'] == E['arms'][a]['check']['sha']; E['arms'][a]['check'] = c; print(s, a, {k: v for k, v in c.items() if k != 'sha'})
    E['recheck'] = 'D-full-1: all_float32 recomputed with dtype f4'; json.dump(E, open(p, 'w'))

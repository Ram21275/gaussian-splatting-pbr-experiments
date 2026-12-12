"""grid.py: the fixed development grid and job lists (protocol 'Tuning'). Prints shell job lines for run_dev.sh / run_final.sh.
python grid.py loso   -> '<family> <method> <T> <lr> <weight> <train scenes> <held-out dev scene> <model dir> <pred root>'
python grid.py final  -> same fields for the final models (trained on all dev scenes; read from runs2/selected.json)"""
import sys, os, json
R2 = os.environ.get('S2_ROOT', '/media/kavinder/hdd3/RAM/compress_stage1/runs2')
DEV = ['bicycle', 'garden', 'room']
HELDOUT = ['stump', 'flowers', 'treehill', 'counter', 'kitchen', 'bonsai', 'truck', 'train', 'drjohnson', 'playroom']
FAMILIES = {'one1': ('one', 1), 'iter2': ('iter', 2), 'iter4': ('iter', 4), 'flow': ('flow', 1)}   # flow T unused in training
CONFIGS = [f'lr{lr}_{w}' for lr in ('3e-4', '1e-3') for w in ('uniform', 'mass')]

def cfg_name(fam, cfg): return f'{fam}_{cfg}'
def parse(cfg): lr, w = cfg.split('_'); return lr[2:], w

if __name__ == '__main__':
    if sys.argv[1] == 'loso':
        for fam, (m, T) in FAMILIES.items():
            for cfg in CONFIGS:
                lr, w = parse(cfg)
                for out_sc in DEV:
                    tr = ','.join(s for s in DEV if s != out_sc)
                    print(fam, m, T, lr, w, tr, out_sc, f'{R2}/loso/{cfg_name(fam, cfg)}/fold_{out_sc}', f'{R2}/loso_pred/{cfg_name(fam, cfg)}')
    elif sys.argv[1] == 'final':
        sel = json.load(open(f'{R2}/selected.json'))['chosen']
        for fam, (m, T) in FAMILIES.items():
            cfg = sel[fam]['config']; lr, w = parse(cfg)
            print(fam, m, T, lr, w, ','.join(DEV), '-', f'{R2}/final/{cfg_name(fam, cfg)}', f'{R2}/final_pred/{cfg_name(fam, cfg)}')

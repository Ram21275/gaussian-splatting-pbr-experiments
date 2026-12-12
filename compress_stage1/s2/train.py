"""train.py --method one|iter|flow --T <n> --lr <lr> --weight uniform|mass --train sceneA,sceneB[,...] --out <dir>
Resumable: writes <out>/ckpt.pt every --save_every steps (atomic replace) with model, optimizer, scheduler, step, loss history and
all RNG states; on start it resumes from ckpt.pt if present.
Validation: the full run configuration (CONFIG_KEYS) and a fingerprint of the training data (splat counts, z-score statistics,
target hash) are stored in ckpt.pt, final.pt and done.json. A resume, or a skip of a finished run, is allowed only if both match
exactly; otherwise the script exits with an error and touches nothing.
Budget (protocol): 20,000 Adam steps x 8,192 splats, cosine lr decay, same for every method.
--stop_after N (testing only): exit with code 3 right after the checkpoint at step N is written, to exercise resume."""
import sys, os, time, json, argparse, random, hashlib, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=['one', 'iter', 'flow']); ap.add_argument('--T', type=int, default=1)
ap.add_argument('--lr', type=float, required=True); ap.add_argument('--weight', required=True, choices=['uniform', 'mass'])
ap.add_argument('--train', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--batch', type=int, default=8192)
ap.add_argument('--save_every', type=int, default=1000); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--stop_after', type=int, default=None)
a = ap.parse_args()
if a.method == 'one' and a.T != 1: sys.exit('one-step method needs --T 1')
if a.method == 'flow' and a.T != 1: sys.exit('flow is trained with --T 1 (step count is chosen at sampling time)')
CONFIG_KEYS = ('method', 'T', 'lr', 'weight', 'train', 'steps', 'batch', 'seed', 'save_every')
config = {k: getattr(a, k) for k in CONFIG_KEYS}
config['net'] = dict(width=256, tok=128, blocks=3, heads=4, K_dense=K_DENSE, K_merged=K_MERGED, D=D, TOK=TOK, OWN=OWN)
os.makedirs(a.out, exist_ok=True)
dev = 'cuda'
torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)   # before any random op (mass quantile subsample)

# ---------- data (all training scenes on the GPU) ----------
S = []
for sc in a.train.split(','):
    c = load_cache(sc)
    if 'B' not in c: sys.exit(f'{sc} has no target (not a development scene?)')
    A = c['A'].to(dev); B = c['B'].to(dev)
    r = encode_residual(A, B)
    mass = torch.sigmoid(A[:, 10]) * A[:, 3:6].sum(1).exp()
    S.append(dict(name=sc, A=A, G=c['G'].to(dev), idd=c['idx_dense'].to(dev), ida=c['idx_merged'].to(dev), med=c['med_logscale'], r=r, mass=mass))
R = torch.cat([s['r'] for s in S]); mu, sd = R.mean(0), R.std(0).clamp_min(1e-6)      # z-score stats from training scenes only
M = torch.cat([s['mass'] for s in S]); mcap = torch.quantile(M[torch.randperm(len(M), device=dev)[:1000000]], 0.99)
for s in S:
    s['z'] = (s['r'] - mu) / sd
    s['w'] = s['mass'].clamp(max=mcap)                                                  # mass weight clipped at the 99th percentile
wmean = torch.cat([s['w'] for s in S]).mean()
for s in S: s['w'] = s['w'] / wmean if a.weight == 'mass' else torch.ones_like(s['w'])
counts = torch.tensor([len(s['A']) for s in S], dtype=torch.float); probs = counts / counts.sum()
h = hashlib.sha256()
for s in S: h.update(s['name'].encode()); h.update(s['r'].cpu().numpy().tobytes()); h.update(s['G'][:, :3].cpu().numpy().tobytes())
fingerprint = dict(counts={s['name']: len(s['A']) for s in S}, dense={s['name']: len(s['G']) for s in S}, data_sha256=h.hexdigest(),
                   mu=[round(float(x), 6) for x in mu], sd=[round(float(x), 6) for x in sd])
stats = dict(mu=mu.cpu(), sd=sd.cpu(), config=config, fingerprint=fingerprint,
             **{k: config[k] for k in ('method', 'T', 'lr', 'weight', 'train', 'steps', 'batch', 'seed')})

def check(other, what):
    """exact match of configuration and data fingerprint, else stop without touching anything"""
    if other.get('config') != config: sys.exit(f'{what}: configuration differs\n  stored {other.get("config")}\n  now    {config}')
    if other.get('fingerprint') != fingerprint: sys.exit(f'{what}: training data differs from the stored fingerprint')

if os.path.exists(f'{a.out}/done.json'):
    check(json.load(open(f'{a.out}/done.json')), 'done.json')
    if not os.path.exists(f'{a.out}/final.pt'): sys.exit('done.json without final.pt')
    check(torch.load(f'{a.out}/final.pt', map_location='cpu', weights_only=False)['stats'], 'final.pt')
    print('done already, configuration verified', a.out); sys.exit(0)

def batch():
    """a batch of a.batch splats; scenes drawn in proportion to their splat count"""
    nsc = torch.multinomial(probs, a.batch, replacement=True, generator=gen_cpu).bincount(minlength=len(S))
    own, tok, z, w = [], [], [], []
    for s, n in zip(S, nsc.tolist()):
        if n == 0: continue
        i = torch.randint(0, len(s['A']), (n,), device=dev, generator=gen)
        PA = s['A'][i]
        own.append(own_feats(PA, s['med']))
        tok.append(torch.cat([tokens(PA, s['idd'][i], s['G'], True), tokens(PA, s['ida'][i], s['A'], False)], 1))
        z.append(s['z'][i]); w.append(s['w'][i])
    return torch.cat(own), torch.cat(tok), torch.cat(z), torch.cat(w)

# ---------- model, optimiser, resume ----------
net = Net().to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
gen = torch.Generator(device=dev); gen.manual_seed(a.seed); gen_cpu = torch.Generator(); gen_cpu.manual_seed(a.seed)
step, elapsed, losses, step_times = 0, 0.0, [], []
ck = f'{a.out}/ckpt.pt'
if os.path.exists(ck):
    c = torch.load(ck, map_location='cpu', weights_only=False)
    check(c['stats'], 'ckpt.pt')
    net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
    step, elapsed, losses, step_times = c['step'], c['elapsed'], c['losses'], c['step_times']
    gen.set_state(c['gen']); gen_cpu.set_state(c['gen_cpu']); torch.set_rng_state(c['rng_cpu']); torch.cuda.set_rng_state(c['rng_cuda'])
    np.random.set_state(c['rng_np']); random.setstate(c['rng_py'])
    print('resumed at step', step, flush=True)

def save(path):
    d = dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, elapsed=elapsed, losses=losses,
             step_times=step_times, stats=stats, gen=gen.get_state(), gen_cpu=gen_cpu.get_state(), rng_cpu=torch.get_rng_state(),
             rng_cuda=torch.cuda.get_rng_state(), rng_np=np.random.get_state(), rng_py=random.getstate())
    torch.save(d, path + '.tmp'); os.replace(path + '.tmp', path)

torch.cuda.reset_peak_memory_stats(); net.train()
while step < a.steps:
    torch.cuda.synchronize(); t0 = time.time()
    own, tok, z, w = batch()
    ctx = net.encode(own, tok)
    noise = torch.randn(z.shape, device=dev, generator=gen) if a.method == 'flow' else None
    loss = (run_method(net, a.method, a.T, own, ctx, z=noise, target=z) * w).mean()
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    torch.cuda.synchronize(); dt = time.time() - t0; elapsed += dt; step += 1; L = loss.item()
    if not np.isfinite(L): sys.exit(f'non-finite loss at step {step}')
    losses.append(L); step_times.append(dt)
    if step % 200 == 0: print(f'step {step} loss {np.mean(losses[-200:]):.4f} {elapsed:.0f}s', flush=True)
    if step % a.save_every == 0 or step == a.steps:
        save(ck)
        if a.stop_after is not None and step == a.stop_after: print('stop_after', step, flush=True); sys.exit(3)
peak = torch.cuda.max_memory_allocated() / 1e9
torch.save(dict(net=net.state_dict(), stats=stats), f'{a.out}/final.pt.tmp'); os.replace(f'{a.out}/final.pt.tmp', f'{a.out}/final.pt')
st = np.array(step_times[min(10, len(step_times) - 1):])     # skip warm-up steps
dump(f'{a.out}/done.json', dict(config=config, fingerprint=fingerprint, train_sec=elapsed, final_loss=float(np.mean(losses[-200:])),
     step_time_median=float(np.median(st)), peak_mem_GB_last_session=peak, params=sum(p.numel() for p in net.parameters())))
print('finished', a.out, f'{elapsed:.0f}s', f'median step {np.median(st)*1e3:.1f} ms', f'peak {peak:.2f} GB', flush=True)

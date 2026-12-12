"""train.py --method one|iter|flow --T <n> --lr <lr> --weight uniform|mass --train sceneA,sceneB[,...] --out <dir>
Resumable: writes <out>/ckpt.pt every --save_every steps (atomic replace) with model, optimizer, scheduler, step and all RNG states;
on start it resumes from ckpt.pt if present. Finished runs have <out>/final.pt and <out>/done.json and are skipped.
Budget (protocol): 20,000 Adam steps x 8,192 splats, cosine lr decay, same for every method."""
import sys, os, time, json, argparse, random, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=['one', 'iter', 'flow']); ap.add_argument('--T', type=int, default=1)
ap.add_argument('--lr', type=float, required=True); ap.add_argument('--weight', required=True, choices=['uniform', 'mass'])
ap.add_argument('--train', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--batch', type=int, default=8192)
ap.add_argument('--save_every', type=int, default=1000); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
if a.method == 'one': assert a.T == 1
os.makedirs(a.out, exist_ok=True)
if os.path.exists(f'{a.out}/done.json'): print('done already', a.out); sys.exit(0)
dev = 'cuda'
torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)   # before any random op (mass quantile subsample)

# ---------- data (all training scenes on the GPU) ----------
S = []
for sc in a.train.split(','):
    c = load_cache(sc); assert 'B' in c, f'{sc} has no target (not a development scene?)'
    A = c['A'].to(dev); B = c['B'].to(dev)
    r = encode_residual(A, B)
    mass = torch.sigmoid(A[:, 10]) * A[:, 3:6].sum(1).exp()
    S.append(dict(name=sc, A=A, G=c['G'].to(dev), idd=c['idx_dense'].to(dev), ida=c['idx_merged'].to(dev), med=c['med_logscale'], r=r, mass=mass))
R = torch.cat([s['r'] for s in S]); mu, sd = R.mean(0), R.std(0).clamp_min(1e-6)      # z-score stats from training scenes only
M = torch.cat([s['mass'] for s in S]); mcap = torch.quantile(M[torch.randperm(len(M), device=dev)[:1000000]], 0.99)
for s in S:
    s['z'] = (s['r'] - mu) / sd
    w = s['mass'].clamp(max=mcap); s['w'] = w                                          # mass weight clipped at the 99th percentile
wmean = torch.cat([s['w'] for s in S]).mean()
for s in S: s['w'] = s['w'] / wmean if a.weight == 'mass' else torch.ones_like(s['w'])
counts = torch.tensor([len(s['A']) for s in S], dtype=torch.float); probs = counts / counts.sum()
stats = dict(mu=mu.cpu(), sd=sd.cpu(), train=a.train, method=a.method, T=a.T, lr=a.lr, weight=a.weight, steps=a.steps, batch=a.batch, seed=a.seed)

def batch(gen):
    """a batch of 8,192 splats; scenes drawn in proportion to their splat count"""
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
step, elapsed, log = 0, 0.0, []
ck = f'{a.out}/ckpt.pt'
if os.path.exists(ck):
    c = torch.load(ck, map_location='cpu', weights_only=False)
    assert c['stats']['method'] == a.method and c['stats']['T'] == a.T and c['stats']['lr'] == a.lr and c['stats']['weight'] == a.weight and c['stats']['train'] == a.train, 'checkpoint from a different configuration'
    net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
    step, elapsed, log = c['step'], c['elapsed'], c['log']
    gen.set_state(c['gen']); gen_cpu.set_state(c['gen_cpu']); torch.set_rng_state(c['rng_cpu']); torch.cuda.set_rng_state(c['rng_cuda'])
    np.random.set_state(c['rng_np']); random.setstate(c['rng_py'])
    print('resumed at step', step)

def save(path):
    d = dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, elapsed=elapsed, log=log, stats=stats,
             gen=gen.get_state(), gen_cpu=gen_cpu.get_state(), rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(),
             rng_np=np.random.get_state(), rng_py=random.getstate())
    torch.save(d, path + '.tmp'); os.replace(path + '.tmp', path)

net.train(); run = 0.0
while step < a.steps:
    torch.cuda.synchronize(); t0 = time.time()
    own, tok, z, w = batch(gen)
    ctx = net.encode(own, tok)
    noise = torch.randn(z.shape, device=dev, generator=gen) if a.method == 'flow' else None
    loss = (run_method(net, a.method, a.T, own, ctx, z=noise, target=z) * w).mean()
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    torch.cuda.synchronize(); elapsed += time.time() - t0; step += 1; run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
    if not np.isfinite(loss.item()): raise RuntimeError(f'non-finite loss at step {step}')
    if step % 200 == 0: log.append((step, run)); print(f'step {step} loss {run:.4f} {elapsed:.0f}s', flush=True)
    if step % a.save_every == 0 or step == a.steps: save(ck)
torch.save(dict(net=net.state_dict(), stats=stats), f'{a.out}/final.pt.tmp'); os.replace(f'{a.out}/final.pt.tmp', f'{a.out}/final.pt')
dump(f'{a.out}/done.json', dict(**{k: v for k, v in stats.items() if k not in ('mu', 'sd')}, train_sec=elapsed, final_loss=run, params=sum(p.numel() for p in net.parameters())))
print('finished', a.out, f'{elapsed:.0f}s')

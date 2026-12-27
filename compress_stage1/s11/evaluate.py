"""evaluate.py <scene> : held-out metrics for input 10%, the three generated 25%, direct 25% and dense; figures (protocol.md)."""
import os, sys, json, csv, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(1, f'{H}/../s10'); sys.path.append(f'{H}/../s3')
from invsplit import L
D = f'{L.S1}/backward'; OUT = f'{H}/results'
MODELS = ('input10', 'longest', 'cost', 'real', 'direct25', 'dense')
NAMES = dict(photo='Real photograph', dense='Original dense', direct25='Direct NanoGS 25%', real='Generated 25% (real neighbours)',
             input10='Input NanoGS 10%', longest='Generated 25% (longest axis)', cost='Generated 25% (official cost)')

def path(scene, m):
    return dict(input10=f'{L.S1}/runs/{scene}/A_0.1/point_cloud.ply', direct25=f'{L.S1}/runs/{scene}/A_0.25/point_cloud.ply',
                dense=L.dense_ply(scene)).get(m, f'{D}/{scene}/{m}/point_cloud.ply')

def font(n):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', n)
    except OSError: return ImageFont.load_default()

def u8(t): return Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8))

def figure(cols, tiles, counts, crops, out, title, boxes=True):
    """one row of full frames with titles and splat counts, then one detail row per crop window at the same zoom"""
    w, h = tiles[cols[0]].size; head = 92; gap = 8; zoom = 3; cell = w + gap
    crop_h = max(c['size'] for c in crops) * zoom; H_ = 50 + head + h + len(crops) * (40 + crop_h)
    im = Image.new('RGB', (cell * len(cols) - gap, H_), 'white'); d = ImageDraw.Draw(im); d.text((8, 8), title, fill='black', font=font(30))
    colors = ((230, 40, 40), (30, 110, 230))
    for k, c in enumerate(cols):
        x = k * cell; d.text((x + 8, 56), NAMES[c], fill='black', font=font(34))
        d.text((x + 8, 100), f'{counts[c]:,} splats' if c in counts else 'held-out photo', fill=(90, 90, 90), font=font(30))
        frame = tiles[c].copy()
        if boxes:
            fd = ImageDraw.Draw(frame)
            for n, cr in enumerate(crops): fd.rectangle([cr['x'], cr['y'], cr['x'] + cr['size'], cr['y'] + cr['size']], outline=colors[n % 2], width=4)
        im.paste(frame, (x, 50 + head))
        for n, cr in enumerate(crops):
            y = 50 + head + h + n * (40 + crop_h); s = cr['size']
            if k == 0: d.text((8, y + 6), f'{cr["kind"]} detail: x={cr["x"]} y={cr["y"]} {s}x{s}px, {zoom}x nearest', fill=colors[n % 2], font=font(26))
            im.paste(tiles[c].crop((cr['x'], cr['y'], cr['x'] + s, cr['y'] + s)).resize((s * zoom, s * zoom), Image.NEAREST), (x, y + 40))
    os.makedirs(os.path.dirname(out), exist_ok=True); im.save(out); return im

def preview(im, out, width=2600):
    s = width / im.width; im.resize((width, int(im.height * s)), Image.LANCZOS).save(out)

@torch.no_grad()
def main(scene):
    from alib import s1_cpu_images
    s1 = s1_cpu_images(); a, g0, sc = s1.load_scene(scene); te = sc.getTestCameras(); del g0; torch.cuda.empty_cache()
    from lpipsPyTorch.modules.lpips import LPIPS
    from utils.loss_utils import ssim
    lp = LPIPS('vgg', '0.1').cuda().eval()
    def scores(x, y): return dict(psnr=float(s1.psnr(x[None], y[None]).item()), ssim=float(ssim(x[None], y[None]).item()), lpips=float(lp(x[None], y[None]).item()))
    crops = json.load(open(f'{L.S1}/runs/{scene}/crops.json')); figpos = sorted({c['pos'] for c in crops})
    assert all(te[c['pos']].image_name == c['cam'] for c in crops)
    R, counts, per = {}, {}, {m: [] for m in MODELS}; ref = []
    for m in ('direct25',) + tuple(x for x in MODELS if x != 'direct25'):
        g = s1.GaussianModel(a.sh_degree); g.load_ply(path(scene, m)); counts[m] = int(g.get_xyz.shape[0]); assert counts[m] == s1.count_ply(path(scene, m))
        R[m] = {}
        for i, c in enumerate(te):
            im = s1.rend(g, c); gt = c.original_image[:3].cuda().clamp(0, 1)
            if m == 'direct25': ref.append(im.cpu())
            row = dict(scene=scene, model=m, cam=c.image_name, count=counts[m], **scores(im, gt))
            row.update({f'{k}_vs_direct25': v for k, v in scores(im, ref[i].cuda()).items()} if m != 'direct25' else {})
            per[m].append(row)
            if i in figpos: R[m][i] = im.cpu()
        del g; torch.cuda.empty_cache()
        print(scene, m, counts[m], {k: round(float(np.mean([r[k] for r in per[m]])), 4) for k in ('psnr', 'ssim', 'lpips')}, flush=True)
    json.dump(dict(scene=scene, counts=counts, per_view=per), open(f'{D}/{scene}/eval.json', 'w'))
    for i in figpos:
        cam = te[i].image_name.split('.')[0]; cr = [c for c in crops if c['pos'] == i]
        tiles = {m: u8(R[m][i]) for m in MODELS}; tiles['photo'] = u8(te[i].original_image[:3].cpu())
        full = f'{D}/figures/{scene}_{cam}'
        os.makedirs(f'{full}', exist_ok=True)
        for k, t in tiles.items(): t.save(f'{full}/{k}.png')
        for kind, cols in (('main', ['photo', 'dense', 'direct25', 'real', 'input10']), ('selectors', ['photo', 'direct25', 'longest', 'cost', 'real', 'input10'])):
            im = figure(cols, tiles, counts, cr, f'{full}_{kind}.png', f'{scene}, held-out view {te[i].image_name}')
            preview(im, f'{OUT}/{kind}_{scene}_{cam}.png')
        photo = te[i].original_image[:3].cpu().clamp(0, 1); gain = 4
        err = {m: u8((R[m][i] - photo).abs().mean(0, keepdim=True).expand(3, -1, -1) * gain) for m in MODELS}; err['photo'] = tiles['photo']
        im = figure(['photo', 'dense', 'direct25', 'real', 'input10'], err, counts, cr, f'{full}_error.png',
                    f'{scene}, {te[i].image_name}: |render - photo|, mean over RGB, x{gain} (black = equal)', boxes=False)
        preview(im, f'{OUT}/error_{scene}_{cam}.png')

if __name__ == '__main__': os.makedirs(OUT, exist_ok=True); main(sys.argv[1])

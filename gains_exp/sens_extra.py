"""Exploratory: principal angle / v7 class at other roughness values, and patch overlay images."""
import sys; sys.path.insert(0,"/home/kavinder/RAM/gaussian-splatting/gains_exp")
import os; sys.path.insert(0,os.getcwd())
from sens import *
from PIL import Image
c=Ctx(sys.argv[1]); ps,_=choose_patches(c); sav=torch.load(f"{OUT}/{sys.argv[1]}_patches.pt",weights_only=False)
assert len(ps)==len(sav) and all(torch.equal(a["ids"].cpu(),b["ids"]) for a,b in zip(ps,sav)),"patches not reproducible"
out={}
for ro in (.15,.5):
    P.rough_override=ro; D=[map_derivs(c,cam)[0] for cam in c.cams]; L=[]
    for p in ps:
        J,_=jac_ad(c,p,D); F=torch.cat([j.reshape(-1,7) for j in J]).double(); L.append((F.T@F/(3*sum(p["px"]))).cpu().tolist())
    out[ro]=L
P.rough_override=None; json.dump(out,open(f"{OUT}/{sys.argv[1]}_extra.json","w"))
col=dict(glossy=[1,.2,.2],diffuse=[.2,.5,1],semi=[1,.8,0],mixed=[.2,1,.3]); ims=[]
for v in (0,2,4,6):
    with torch.no_grad(): im=c.R(c.cams[v])["render"].clamp(0,1)
    for p in ps:
        w=(patch_weight(c,c.cams[v],p["ids"])).clamp(0,1)*.65; im=im*(1-w)+torch.tensor(col[p["cls"]],device="cuda")[:,None,None]*w
    ims.append(im)
Image.fromarray((torch.cat(ims,2).permute(1,2,0).cpu().numpy()*255).astype("uint8")).resize((1600,400)).save(f"{OUT}/{sys.argv[1]}_patches.png"); print("ok",sys.argv[1])

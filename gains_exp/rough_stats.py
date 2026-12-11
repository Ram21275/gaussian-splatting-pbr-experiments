"""Learned roughness per Gaussian vs ground truth and trivial full-frame MSE baselines (every 5th test view)."""
import numpy as np, sys, os
from plyfile import PlyData
from PIL import Image
R="/media/kavinder/hdd3/RAM/gaussian-splatting"; sg=lambda x:1/(1+np.exp(-x)); q=[5,25,50,75,95]
for s in sys.argv[1:]:
    print("##",s)
    for it in (16000,23000):
        p=f"{R}/outputs/gains/syn4r/{s}/point_cloud/iteration_{it}/point_cloud.ply"
        if not os.path.exists(p): continue
        v=PlyData.read(p)["vertex"]
        for k in [p.name for p in v.properties]:
            if "rough" in k or "refl" in k: print(it,len(v[k]),k,np.round(np.percentile(sg(v[k]),q),4))
    D=f"{R}/data/syn4r_raw/Synthetic4Relight/{s}/test"; z=[];A=[];tot=0
    for i in range(0,200,5):
        r=np.array(Image.open(f"{D}/{i:03d}_rough.png").convert("L"))/255.; a=np.array(Image.open(f"{D}/{i:03d}_rgba.png"))[...,3]>127
        z.append(((r*a)**2).mean()); A.append(r[a]); tot+=a.size
    A=np.concatenate(A); print("GT object pct",np.round(np.percentile(A,q),3),"| MSE predict0 %.4f best const %.4f"%(np.mean(z),((A-A.mean())**2).sum()/tot))

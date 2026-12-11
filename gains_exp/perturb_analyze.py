import json,sys,numpy as np
from collections import Counter
D="/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase4/"; SC=["hotdog","air_baloons","chair","jugs"]; MT=["P1","P2","P3","P4","P5","P5j"]
R=[json.load(open(D+s+".json")) for s in SC]; LI=R[0]["lights"]; RAD=np.array(R[0]["radii"]); rows=[dict(r,scene=x["scene"]) for x in R for r in x["rows"]]
for r in rows:
    for k in("local","full","realised","base","dirs","G"): r[k]=np.array(r[k])      # local: viewset,light,name,sign,radius
    r["ix"]={m:[i for i,n in enumerate(r["names"]) if n==m or n.startswith(m+"_")] for m in MT}
print("renderer check",max(x["check"] for x in R),"patches",len(rows)//3,"held-out px<100:",sum(r["cnt"][1]<100 for r in rows)//3)
rng=np.random.default_rng(0)
# P5j optimality against random search
g=[]
for r in rows[::7]:
    a=rng.normal(size=(200000,2));b=rng.normal(size=(200000,5));v=np.concatenate([a/np.linalg.norm(a,axis=1)[:,None],b/np.linalg.norm(b,axis=1)[:,None]],1)/2**.5
    q=np.einsum("ni,ij,nj->n",v,r["G"],v).min();j=r["dirs"][r["names"].index("P5j")];g.append((j@r["G"]@j)/q)
print("P5j / best of 200k random joint (<=1 expected): max %.4f"%max(g))
def budget(r,i,s,eps,vs,key="local"):                 # relit error (per light) when captured/fitted local error first reaches eps
    o=r["local"][0,0,i,s]; y=r[key][vs][:,i,s]; k=np.argmax(o>=eps)
    if o[k]<eps: return None
    x=np.concatenate([[0],o]); Y=np.concatenate([np.zeros((len(y),1)),y],1); t=(eps-x[k])/(x[k+1]-x[k]+1e-30); return Y[:,k]+t*(Y[:,k+1]-Y[:,k]), np.concatenate([[0],RAD])[k]+t*(RAD[k]-([0]+list(RAD))[k])
def bud(r,m,eps,vs=0,key="local"):
    L=[budget(r,i,s,eps,vs,key) for i in r["ix"][m] for s in (0,1)]; ok=[x for x in L if x]; n=len(L)
    return (np.mean([x[0] for x in ok],0),np.mean([x[1] for x in ok]),len(ok)/n) if ok else (None,None,0.)
def ci(x):
    x=np.asarray(x); b=np.median(x[rng.integers(0,len(x),(5000,len(x)))],1); return np.median(x),*np.percentile(b,[2.5,97.5])
for op in ["trained","r0.3","r0.5"]:
    L=[r for r in rows if r["op"]==op]; print("\n################",op)
    sh=lambda r,m:(r["dirs"][r["ix"][m][0]][:2]**2).sum()
    print("P2 param",dict(Counter(["n1","n2","aR","aG","aB","rough","metal"][int(np.argmax(np.abs(r["dirs"][r["ix"]["P2"][0]])))] for r in L)),"| P5 normal share med %.3f; 10-90%%: %d"%(np.median([sh(r,"P5") for r in L]),sum(.1<=sh(r,"P5")<=.9 for r in L)),"| |P5.P3|>.99: %d"%sum(abs(r["dirs"][r["ix"]["P5"][0]]@r["dirs"][r["ix"]["P3"][0]])>.99 for r in L),"|P5.P2|>.99: %d"%sum(abs(r["dirs"][r["ix"]["P5"][0]]@r["dirs"][r["ix"]["P2"][0]])>.99 for r in L))
    print("base radiance RMS per light",dict(zip([l[:10] for l in LI],np.median([r["base"][0] for r in L],0).round(3))))
    for key in("local","full"):
        print(f"-- fixed radius, {key} RMS x1000 (median over patches; mean of signs): obs/fitted | obs/unseen | held/fitted | held/unseen | realised")
        for m in MT:
            o=[]
            for ri in (2,3,4):
                q=[]
                for r in L:
                    if r["cnt"][1]<100: h=[np.nan,np.nan]
                    else: h=[r[key][1,0][r["ix"][m]][:,:,ri].mean(),r[key][1,1:][:,r["ix"][m]][...,ri].mean()]
                    q.append([r[key][0,0][r["ix"][m]][:,:,ri].mean(),r[key][0,1:][:,r["ix"][m]][...,ri].mean(),*h,r["realised"][r["ix"][m]][:,:,ri].mean()])
                o.append("r%.2f: "%RAD[ri]+" ".join("%7.3f"%(1000*x) for x in np.nanmedian(q,0)[:4])+" %.2f"%np.nanmedian(q,0)[4])
            print(f"  {m:4s}"," || ".join(o))
    for eps in (.002,.005,.01):
        B={m:[bud(r,m,eps) for r in L] for m in MT}; H={m:[bud(r,m,eps,1) for r in L] for m in MT}
        print(f"-- budget {eps}: relit local RMS x1000 captured views [med over reaching patches], reach = mean share of signed dirs, patches reaching, radius")
        for m in MT:
            ok=[b for b in B[m] if b[0] is not None]; hk=[h[0][1:].mean() for h,r in zip(H[m],L) if h[0] is not None and r["cnt"][1]>=100]
            print("  %-4s relit %.2f held-out relit %.2f held-out fitted %.2f reach %.2f patches %d radius %.3f"%(m,1000*np.median([b[0][1:].mean() for b in ok]) if ok else -1,1000*np.median(hk) if hk else -1,1000*np.median([h[0][0] for h,r in zip(H[m],L) if h[0] is not None and r["cnt"][1]>=100]) if hk else -1,np.mean([b[2] for b in B[m]]),len(ok),np.median([b[1] for b in ok]) if ok else -1))
        for a in("P5","P5j"):
            for b in("P1","P2","P3","P4"):
                z=[(r["scene"],np.log(x[0][1:].mean()/y[0][1:].mean())) for r,x,y in zip(L,B[a],B[b]) if x[0] is not None and y[0] is not None]
                if len(z)<5: print(f"   {a}/{b}: only {len(z)} patches"); continue
                v=[q for _,q in z]; m,l,h=np.exp(ci(v)); sc=[np.exp(np.median([q for s,q in z if s==S])) if any(s==S for s,_ in z) else np.nan for S in SC]
                print(f"   {a}/{b}: {m:.2f} [{l:.2f}, {h:.2f}] n={len(z)} scenes",np.round(sc,2),"PASS" if m>1.1 and l>1 and np.sum(np.array(sc)>1)>=3 else "")
    if "-l" in sys.argv:
        for a,b in(("P5","P3"),("P5j","P3"),("P5j","P4")):
            print("   per light",a,"/",b,[round(float(np.exp(np.median([np.log(x[0][l]/y[0][l]) for x,y in ((bud(r,a,.005),bud(r,b,.005)) for r in L) if x[0] is not None and y[0] is not None]))),2) for l in range(1,7)])
        for cl in("diffuse","glossy","semi","mixed"):
            print("   class",cl,{f"{a}/{b}":round(float(np.exp(np.median([np.log(x[0][1:].mean()/y[0][1:].mean()) for x,y in ((bud(r,a,.005),bud(r,b,.005)) for r in L if r["cls"]==cl) if x[0] is not None and y[0] is not None] or [np.nan]))),2) for a,b in(("P5","P3"),("P5","P4"),("P5j","P3"),("P5j","P4"))})

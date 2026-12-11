"""Phase 3 analysis: applies the decision rule in GAINS_PLAN.md to the saved 7x7 Gram matrices."""
import json,sys,numpy as np
from collections import Counter
D="/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase23/"; SC=["hotdog","air_baloons","chair","jugs"]
NM=["n1","n2","aR","aG","aB","rough","metal"]; N=[0,1]; BL={"normal":[0,1],"albedo":[2,3,4],"rough":[5],"metal":[6]}
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def svd(G):
    w,V=np.linalg.eigh(G); return np.sqrt(np.clip(w[::-1],0,None)),V[:,::-1]
def classify(v,G):
    sh={k:float((v[i]**2).sum()) for k,i in BL.items()}; top=max(sh,key=sh.get); n=lambda a:np.sqrt(max(a@G@a,0))
    vn=np.where(np.arange(7)<2,v,0); vm=v-vn; kap=n(v)/(np.sqrt(n(vn)**2+n(vm)**2)+1e-30)
    if sh[top]>=.9: c="single:"+top
    elif sh["normal"]<.1: c="material-only"
    elif kap<=.5: c="N+M genuine"
    else: c="N+M no-cancel"
    return c,sh,kap
def cosang(G,m):
    f=lambda A:(lambda w,V:V@np.diag(1/np.sqrt(np.maximum(w,w.max()*1e-9)))@V.T)(*np.linalg.eigh(A))
    return float(np.linalg.svd(f(G[np.ix_(N,N)])@G[np.ix_(N,m)]@f(G[np.ix_(m,m)]),compute_uv=False)[0])
def fixrough(G):                       # weakest direction with roughness held fixed
    G2=G.copy(); k=[0,1,2,3,4,6]; w,V=np.linalg.eigh(G[np.ix_(k,k)]); v=np.zeros(7); v[k]=V[:,0]; return v,np.sqrt(max(w[0],0)),np.sqrt(max(w[1],0))
P=[dict(r,scene=s,G=np.array(r["G"])) for s in SC for r in json.load(open(D+s+".json"))["patches"]]
for op in "AB":
    L=[r for r in P if r["op"]==op]; print(f"\n===== {op}: {len(L)} patches; fit RMS median {np.median([r['fit_rms'] for r in L]):.3f}")
    S=np.array([svd(r["G"])[0] for r in L]); print("sigma median",np.median(S,0),"\n  colnorm median",np.median([np.sqrt(np.diag(r["G"])) for r in L],0))
    print("sigma6/sigma7 median %.1f, share <1.5: %d/%d"%(np.median(S[:,5]/S[:,6]),(S[:,5]/S[:,6]<1.5).sum(),len(L)))
    for k in (6,5,4):
        C=[classify(svd(r["G"])[1][:,k],r["G"]) for r in L]; print(f"v{k+1}",dict(Counter(c[0] for c in C)),"mean shares",{b:round(np.mean([c[1][b] for c in C]),2) for b in BL},"kappa med %.2f min %.2f"%(np.median([c[2] for c in C]),min(c[2] for c in C)))
    C=[(classify(fixrough(r["G"])[0],r["G"]),fixrough(r["G"])) for r in L]; print("rough fixed: weakest",dict(Counter(c[0][0] for c in C)),"mean shares",{b:round(np.mean([c[0][1][b] for c in C]),2) for b in BL},"kappa med %.2f"%np.median([c[0][2] for c in C]),"sigma med %.4f gap<1.5: %d"%(np.median([c[1][1] for c in C]),sum(c[1][2]/c[1][1]<1.5 for c in C)))
    for cl in ["diffuse","glossy","semi","mixed"]:
        Q=[r for r in L if r["cls"]==cl]; c7=Counter(classify(svd(r["G"])[1][:,6],r["G"])[0] for r in Q)
        print(f"  {cl:8s} n={len(Q)} v7 {dict(c7)} cos(N,M) med {np.median([cosang(r['G'],[2,3,4,5,6]) for r in Q]):.2f} max {max(cosang(r['G'],[2,3,4,5,6]) for r in Q):.2f}")
    a=np.array([cosang(r["G"],[2,3,4,5,6]) for r in L]); print("cos(N,M) all: med %.2f, 90pct %.2f max %.2f; hideable fraction (1-sin) med %.3f max %.3f"%(np.median(a),np.percentile(a,90),a.max(),np.median(1-np.sqrt(1-a**2)),(1-np.sqrt(1-a**2)).max()))
    for nm,m in [("albedo",[2,3,4]),("rough",[5]),("metal",[6])]: b=[cosang(r["G"],m) for r in L]; print("   cos(N,%s) med %.2f max %.2f"%(nm,np.median(b),max(b)))
    for nm,sc in [("normal x2",[2,2,1,1,1,1,1]),("normal x0.5",[.5,.5,1,1,1,1,1]),("rough x3",[1,1,1,1,1,3,1]),("metal x3",[1,1,1,1,1,1,3]),("rough,metal x3",[1,1,1,1,1,3,3])]:
        d=np.diag(sc); C=[classify(svd(d@r["G"]@d)[1][:,6],d@r["G"]@d)[0] for r in L]; print("  units",nm,dict(Counter(C)))
    st=lambda r,k:max(x[2] for x in r["step"] if x[0]==k); print("actual unit step, max of both signs, median: v1 %.4f v5 %.4f v6 %.4f v7 %.4f"%tuple(np.median([st(r,k) for r in L]) for k in (0,4,5,6)),"| v7 < 1/255:",sum(st(r,6)<1/255 for r in L),"| v7 < fit rms:",sum(st(r,6)<r["fit_rms"] for r in L),"v6<1/255",sum(st(r,5)<1/255 for r in L))
    F=[r for r in L if "fd" in r]
    for h in ("0.1","0.5","1.0"):
        GF=[np.array(r["fd"][h]["G"]) for r in F]; print("  finite h",h,"v7",dict(Counter(classify(svd(g)[1][:,6],g)[0] for g in GF)),"cos(N,M) med %.2f max %.2f"%(np.median([cosang(g,[2,3,4,5,6]) for g in GF]),max(cosang(g,[2,3,4,5,6]) for g in GF)))
    if "-v" in sys.argv:
        for r in L:
            s,V=svd(r["G"]); c=classify(V[:,6],r["G"]); print(r["scene"][:6],r["i"],r["cls"],c[0],"k%.2f"%c[2],"s7/s6 %.4f %.4f"%(s[6],s[5]),V[:,6],"cos %.2f"%cosang(r["G"],[2,3,4,5,6]))

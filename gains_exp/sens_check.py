import json,sys,numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for s in sys.argv[1:]:
    R=json.load(open(f"/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase23/{s}.json"))
    for r in R["patches"]:
        if "fd" not in r: continue
        print(s,r["op"],r["i"],r["cls"],"ng",r["n_gauss"],"px",sum(r["px"]),"fit %.3f"%r["fit_rms"],"state",np.round(r["state"]["albedo"],2),"r%.4f m%.4f"%(r["state"]["rough"],r["state"]["metal"]))
        print("  rev err",np.array(r["reverse_relerr"]),"colnorm",np.sqrt(np.diag(r["G"])),"sig",np.array(r["sigma"]))
        for h,f in r["fd"].items(): print("  h",h,"cos",np.array(f["col_cos"]),"ratio",np.array(f["col_ratio"]))
        print("  step",[(a,b,round(c,4)) for a,b,c in r["step"]])

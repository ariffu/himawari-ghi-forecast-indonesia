import os,pandas as pd
O=os.path.dirname(os.path.abspath(__file__))
r=pd.read_csv(O+"/latensi_ci.csv"); k=pd.read_csv(O+"/penalti_strata.csv"); k["cls"]=k.cls.astype(str)
N=dict(banten="Banten",bengkulu="Bengkulu",jambi="Jambi",jogja="Yogyakarta",kalbar="West Kalimantan",semarang="Central Java")
f=lambda x,n:f"{x:+.{n}f}".replace("-","−")
out=[]
for a in("core","full"):
    out.append(f"\n**{a}**\n\n| Station | n / days | d (min) | R² | RMSE | SS | G (ΔR²) | A (ΔR²) | L (%) |\n|---|---|---:|---:|---:|---:|---|---|---|")
    for x in r[r.set==a].itertuples():
        out.append(f"| {N[x.site]} | {x.n} / {x.days} | {x.d} | {x.R2:.4f} | {x.RMSE:.1f} | {x.SS:.3f} | {f(x.G,4)} [{f(x.Glo,4)}, {f(x.Ghi,4)}] | "+("— | — |" if x.d==0 else f"{f(x.A,4)} [{f(x.Alo,4)}, {f(x.Ahi,4)}] | {x.L:.0f} [{x.Llo:.0f}, {x.Lhi:.0f}] |"))
for st,lab in(("sp_error",("stable","moderate","changing")),("kc_std60",("calm","middle","most variable")),("hour",("06–10","10–14","14–18"))):
  for a in("core","full"):
    q=k[(k.d==10)&(k.strat==st)&(k.set==a)]
    out.append(f"\n**{st} {a} +10**\n\n| Station | "+" | ".join(f"{l}: Δ MSE; share of origins → excess" for l in lab)+" | contrast last−first |\n|---|---|---|---|---|")
    for s in N:
        z=q[q.site==s]; c=[]
        for l in "012":
            w=z[z.cls==l].iloc[0]; c.append(f"{f(w.pen,0)} [{f(w.plo,0)}, {f(w.phi,0)}]; n={int(w.n)}, {int(w.days)} d; {w.share_n:.0f}% → {w.share:.0f}% [{w.slo:.0f}, {w.shi:.0f}]; rel {w.pen_rel:+.1f}%".replace("-","−"))
        w=z[z.cls=="2-0"].iloc[0]; out.append(f"| {N[s]} | "+" | ".join(c)+f" | {f(w.pen,0)} [{f(w.plo,0)}, {f(w.phi,0)}] |")
open(O+"/tabel_v6a.md.txt","w",encoding="utf-8").write("\n".join(out))
print(r[r.d>0].groupby(["set","d"])[["G","Glo","A","Alo","L","Llo","Lhi"]].agg(["min","max"]).round(4).to_string())
print("minG0",r.groupby("set").minG0.min(), "r2 drop/RMSE/SS", )
for a in("core","full"):
  p=r[r.set==a].pivot(index="site",columns="d",values="RMSE"); print(a,(p.sub(p[0],axis=0)).round(2).to_string())
  p=r[r.set==a].pivot(index="site",columns="d",values="SS"); print((p.sub(p[0],axis=0)).round(4).to_string())
print(r[r.set=="full"].pivot(index="site",columns="d",values="L").round(0)); print(r[(r.d==10)][["site","set","G","L","Llo","Lhi"]].round(3))
q=k[k.cls=="2-0"]; q=q.assign(sig=(q.plo>0).astype(int)-(q.phi<0)); print(q.groupby(["strat","set","d"]).sig.agg(list))
print(k[k.cls!="2-0"].groupby(["strat","set","d","cls"])[["pen","pen_rel","share","slo","share_n"]].agg(["min","max"]).round(1).loc[lambda t:t.index.get_level_values("d").isin([10,30,60])].to_string())

# Apakah kanal DNI logger Jambi diukur? Neraca DNI*sin(h) vs GHI-DHI pada berkas logger mentah (per berkas, cerah)
import zipfile,glob,io,numpy as np,pandas as pd,pvlib,warnings; warnings.simplefilter("ignore")
Z=zipfile.ZipFile(glob.glob(r"C:/Users/ariff/Documents/6site_data_asrs/*JAMBI*.zip")[0])
for n in sorted(Z.namelist()):
    if not n.lower().endswith(".dat"): continue
    b=Z.read(n).decode("latin1").splitlines()
    if "TOA5" not in b[0]: continue
    c=[x.strip('"') for x in b[1].split(",")]; u=[x.strip('"') for x in b[2].split(",")]
    d=pd.read_csv(io.StringIO("\n".join(b[4:])),header=None,names=c,na_values=["NAN"],on_bad_lines="skip",low_memory=False)
    f=lambda *k:next((x for x in c if any(x.lower().startswith(q) for q in k) and ("avg" in x.lower() or "round" in x.lower())),None)
    D,H,G=f("dni"),f("diffuse"),f("global")
    if not(D and H and G): print(n.split("/")[-1],"kolom?",c[:14]); continue
    t=pd.to_datetime(d.TIMESTAMP,errors="coerce"); ok=t.notna(); d=d[ok]; t=pd.DatetimeIndex(t[ok])
    h=pvlib.solarposition.get_solarposition(t.tz_localize("Asia/Jakarta"),-1.601,103.494).apparent_elevation.to_numpy()
    x=pd.DataFrame({"dni":pd.to_numeric(d[D],errors="coerce").to_numpy(),"dhi":pd.to_numeric(d[H],errors="coerce").to_numpy(),"ghi":pd.to_numeric(d[G],errors="coerce").to_numpy(),"s":np.sin(np.radians(h))}); x=x[(h>20)&(x.ghi>200)].dropna()
    if len(x)<200: print(n.split("/")[-1],"n",len(x)); continue
    r=(x.dni*x.s+x.dhi)/x.ghi; e=x.ghi-x.dhi-x.dni*x.s
    print(n.split("/")[-1][:34],"n",len(x),"DNI p95 %.0f"%x.dni.quantile(.95),"rasio median %.3f IQR %.3f"%(r.median(),r.quantile(.75)-r.quantile(.25)),"|sisa|<0,5: %.0f%%"%(100*(e.abs()<.5).mean()),"r %.2f"%np.corrcoef(x.dni*x.s,x.ghi-x.dhi)[0,1],"kd %.2f"%(x.dhi/x.ghi).median(),u[c.index(D)])

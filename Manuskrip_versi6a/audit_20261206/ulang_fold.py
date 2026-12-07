"""Ulang S12 dengan batas ketersediaan label. Satu proses per stasiun."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parents[4] / "solardata_new_v2/paper_v2_clpbanten/114_pendukung_v610"
DATA = Path.home()/"Documents/Balai_data_v6_10"
SITES = ["banten","bengkulu","jambi","jogja","kalbar","semarang"]


def replace_once(src, old, new):
    if src.count(old)!=1:
        raise ValueError(f"Periksa versi skrip sumber sebelum mengganti {old!r}")
    return src.replace(old,new)


def run_site(site):
    os.environ.update(DATA_DIR=str(DATA/"00_data"),CLEARSKY_DIR=str(DATA/"clearsky"),
                      CLP_EKSTRA_DIR=str(DATA/"clp_ekstra"),FEATSET="P2F",CLEARSKY="IP")
    for name in ["a6_walkforward_6situs","a7_walkforward_arsitektur"]:
        path=SOURCE/(name+".py")
        src=path.read_text(encoding="utf-8")
        dest=OUT/f"{name}_{site}.csv"
        out_line=next(line for line in src.splitlines() if line.startswith("OUT = "))
        src=replace_once(src,out_line,"OUT = "+repr(str(dest)))
        sys.argv=[str(path)]
        if name.startswith("a6"):
            src=replace_once(src,"for site in SITES:",f"for site in [{site!r}]:")
            src=replace_once(src,"n_jobs=-1","n_jobs=2")
            old="        y = te.y_mean.to_numpy()"
            src=replace_once(src,old,"""        first_issue = te.ts_wib.iloc[0] + pd.Timedelta(minutes=10)
        tr = tr[tr.ts_wib + pd.Timedelta(minutes=70) <= first_issue]
        assert tr.ts_wib.max() + pd.Timedelta(minutes=70) <= first_issue
"""+old)
        else:
            sys.argv+=["--situs",site,"--threads","2"]
            old="        yt, bt = y[te], b[te]; rtr, rva = y[tr] - b[tr], y[va] - b[va]; r2sp = r2_score(yt, bt)"
            src=replace_once(src,old,"""        timestamps = df.ts_wib.to_numpy()
        def eligible(indices, next_indices):
            selected = indices[timestamps[indices] + np.timedelta64(70, "m") <= timestamps[next_indices[0]] + np.timedelta64(10, "m")]
            assert timestamps[selected[-1]] + np.timedelta64(70, "m") <= timestamps[next_indices[0]] + np.timedelta64(10, "m")
            return selected
        tr = eligible(tr, va)
        va = eligible(va, te)
"""+old)
        exec(compile(src,str(path),"exec"),{"__file__":str(path),"__name__":"__main__"})


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--site",choices=SITES)
    site=args.parse_args().site
    if site:
        run_site(site)
    else:
        def launch(s):
            subprocess.run([sys.executable,"-B","-W","ignore","-u",__file__,"--site",s],check=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(launch,SITES))

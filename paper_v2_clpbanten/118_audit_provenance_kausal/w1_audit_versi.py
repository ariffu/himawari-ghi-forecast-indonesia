# Tahap 118 / w1 — audit empiris rantai versi L4 -> V6.11 (read-only).
# Integritas SHA256.txt, diff kolom slot-per-slot tiap pasangan versi, uji fisis & konsistensi target.
# Jalankan: python w1_audit_versi.py [keluaran.json]   (default: w1_audit_versi.json di folder ini)
import duckdb, hashlib, json, os, sys, tempfile
from pathlib import Path

D = Path(r"C:\Users\ariff\Documents")
A = D / "_Arsip_Balai_v5"
L4 = D / r"Balai Obsidian\Balai\solardata_new_v2\solar_harmonised_clpbanten_v2.duckdb"
V = [  # (nama, folder versi, induk)
    ("T00",      D / r"Balai Obsidian\Balai\solardata_new_v2\paper_v2_clpbanten", "L4"),
    ("v5",       A / r"AMAN_DIHAPUS\data\Balai_data_v5", "T00"),
    ("v5_seragam", A / r"AMAN_DIHAPUS\data\Balai_data_v5_seragam", "v5"),
    ("v5_ralat83", A / r"data\Balai_data_v5_ralat83", "v5_seragam"),
    ("v5_valid85", A / r"AMAN_DIHAPUS\data\Balai_data_v5_valid85", "v5_ralat83"),
    ("v5_final", A / r"AMAN_DIHAPUS\data\Balai_data_v5_final", "v5_valid85"),
    ("v5_final87", D / "Balai_data_v5_final87", "v5_final"),
    ("v6",   D / "Balai_data_v6",   "v5_final87"),
    ("v6_1", D / "Balai_data_v6_1", "v6"),
    ("v6_2", D / "Balai_data_v6_2", "v6_1"),
    ("v6_3", D / "Balai_data_v6_3", "v6_2"),
    ("v6_4", D / "Balai_data_v6_4", "v6_3"),
    ("v6_5", D / "Balai_data_v6_5", "v6_3"),
    ("v6_6", D / "Balai_data_v6_6", "v6_5"),
    ("v6_7", D / "Balai_data_v6_7", "v6_6"),
    ("v6_8", D / "Balai_data_v6_8", "v6_7"),
    ("v6_9", D / "Balai_data_v6_9", "v6_8"),
    ("v6_10", D / "Balai_data_v6_10", "v6_9"),
    ("v6_11", D / "Balai_data_v6_11", "v6_10"),
]
SITES = ["banten", "bengkulu", "jambi", "jogja", "kalbar", "semarang"]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_suffix(".json")
TMP = Path(tempfile.gettempdir())  # salinan std.model_base_10min L4 (sementara, di luar vault)
res = {"integritas": {}, "diff": {}, "fisis": {}, "subdir_hash": {}}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()

# 1. integritas SHA256.txt
for n, p, _ in V:
    s = p / "SHA256.txt"
    if not s.exists(): res["integritas"][n] = "tanpa SHA256.txt"; continue
    ok, bad, miss = 0, [], []
    for line in s.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        h, f = line.split(None, 1); f = f.strip().lstrip("*")
        fp = p / f
        if not fp.exists(): miss.append(f); continue
        (ok := ok + 1) if sha(fp) == h.lower() else bad.append(f)
    res["integritas"][n] = {"cocok": ok, "beda": bad, "hilang": miss}
    # hash subfolder pendukung (dari SHA256.txt) untuk cek klaim "identik"
    d = {}
    for line in s.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, f = line.split(None, 1); d[f.strip().lstrip("*").replace("\\", "/")] = h.lower()
    res["subdir_hash"][n] = d
    print("integritas", n, res["integritas"][n], flush=True)

con = duckdb.connect()
con.execute("SET threads=8")
def src(n):
    if n == "L4": return None
    p = dict((a, b) for a, b, _ in V)[n] / "00_data"
    return f"read_parquet('{p.as_posix()}/*_full.parquet', union_by_name=true)"

# 2. diff per pasangan berurutan
for n, p, par in V:
    if par == "L4":
        c4 = duckdb.connect(str(L4), read_only=True)
        c4.execute(f"COPY (select * from std.model_base_10min) TO '{(TMP / 'w1_l4_base.parquet').as_posix()}' (FORMAT parquet)")
        c4.close()
        a = f"read_parquet('{(TMP / 'w1_l4_base.parquet').as_posix()}')"
    else:
        a = src(par)
    b = src(n)
    ca = {r[0]: r[1] for r in con.sql(f"describe select * from {a}").fetchall()}
    cb = {r[0]: r[1] for r in con.sql(f"describe select * from {b}").fetchall()}
    cols = [c for c in cb if c in ca and c not in ("site_id", "ts_wib")]
    def e(c):
        num = any(t in ca[c] for t in ("DOUBLE", "FLOAT", "DECIMAL", "INT")) and any(t in cb[c] for t in ("DOUBLE", "FLOAT", "DECIMAL", "INT"))
        if num:
            return f'sum(case when (x."{c}" is null)<>(y."{c}" is null) or abs(x."{c}"::double-y."{c}"::double)>1e-6 then 1 else 0 end) as "{c}"'
        return f'sum(case when x."{c}"::varchar is distinct from y."{c}"::varchar then 1 else 0 end) as "{c}"'
    q = f"""select coalesce(x.site_id,y.site_id) s, count(x.ts_wib) na, count(y.ts_wib) nb, {', '.join(e(c) for c in cols)}
            from {a} x full join {b} y on x.site_id=y.site_id and x.ts_wib=y.ts_wib group by 1 order by 1"""
    r = con.sql(q); names = r.columns; rows = r.fetchall()
    d = {"induk": par, "kolom_baru": [c for c in cb if c not in ca], "kolom_hilang": [c for c in ca if c not in cb], "per_situs": {}}
    for row in rows:
        d["per_situs"][row[0]] = {"n_induk": row[1], "n": row[2], "berubah": {names[i]: row[i] for i in range(3, len(names)) if row[i]}}
    res["diff"][n] = d
    print("diff", par, "->", n, {s: len(v["berubah"]) for s, v in d["per_situs"].items()}, flush=True)

# 3. fisis & konsistensi per versi
for n, p, _ in V:
    b = src(n)
    cb = [r[0] for r in con.sql(f"describe select * from {b}").fetchall()]
    has = lambda c: c in cb
    chk = {
      "n_baris": "count(*)",
      "dup_slot": "count(*) - count(distinct (site_id, ts_wib))",
      "ghi_neg": "sum(case when ghi_wm2<0 then 1 else 0 end)",
      "dhi_neg": "sum(case when dhi_wm2<0 then 1 else 0 end)",
      "dni_neg": "sum(case when dni_wm2<0 then 1 else 0 end)",
      "refl_neg": "sum(case when reflected_wm2<0 then 1 else 0 end)",
      "ghi_gt_1500": "sum(case when ghi_wm2>1500 then 1 else 0 end)",
      "dhi_gt_ghi_plus50": "sum(case when dhi_wm2>ghi_wm2+50 and ghi_wm2>50 then 1 else 0 end)",
      "albedo_gt_05_ghi200": "sum(case when ghi_wm2>200 and reflected_wm2>0.5*ghi_wm2 then 1 else 0 end)",
      "rad_malam_gt5": "sum(case when solar_elev_deg < -2.5 and (ghi_wm2>5 or dhi_wm2>5 or dni_wm2>5) then 1 else 0 end)",
      "rh_luar_0_100": "sum(case when aws_rh_pct<0 or aws_rh_pct>100 then 1 else 0 end)",
      "suhu_luar_10_45": "sum(case when aws_temp_c<10 or aws_temp_c>45 then 1 else 0 end)",
      "tekanan_luar_950_1030": "sum(case when aws_pressure_hpa<950 or aws_pressure_hpa>1030 then 1 else 0 end)",
      "angin_neg": "sum(case when aws_wind_speed_ms<0 then 1 else 0 end)",
      "hujan_neg": "sum(case when aws_rain_mm<0 then 1 else 0 end)",
      "sincos_bukan_0_1": "sum(case when abs(aws_wind_dir_sin^2+aws_wind_dir_cos^2-1)>1e-6 and abs(aws_wind_dir_sin^2+aws_wind_dir_cos^2)>1e-6 then 1 else 0 end)",
      "cot_gt_150": "sum(case when clp_cot>150 then 1 else 0 end)",
      "cer_nol": "sum(case when clp_cer_um=0 then 1 else 0 end)",
      "flag_awan_vs_cot": "sum(case when clp_cloud_present_int is distinct from (case when clp_cot is null then null when clp_cot>=1 then 1 else 0 end) then 1 else 0 end)",
      "nett_ne_ghi_minus_refl": "sum(case when abs(nett_wm2-(ghi_wm2-reflected_wm2))>0.01 then 1 else 0 end)",
      "okta_luar_0_9": "sum(case when synop_cloud_cover_oktas<0 or synop_cloud_cover_oktas>9 then 1 else 0 end)",
    }
    for k in range(1, 7):
        chk[f"target_h{k}_ne_lead"] = (f"sum(case when ghi_actual_h{k} is distinct from lead_{k} then 1 else 0 end)")
    leads = ", ".join(f"lead(ghi_wm2,{6*k}) over (partition by site_id order by ts_wib) lead_{k}" for k in range(1, 7))
    sel = ", ".join(f"{v} as {k}" for k, v in chk.items())
    q = f"select site_id, {sel} from (select *, {leads} from {b}) group by 1 order by 1"
    try:
        r = con.sql(q); names = r.columns
        res["fisis"][n] = {row[0]: dict(zip(names[1:], row[1:])) for row in r.fetchall()}
    except Exception as ex:
        res["fisis"][n] = {"ERR": str(ex)[:300]}
    print("fisis", n, flush=True)

OUT.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
print("SELESAI", OUT)

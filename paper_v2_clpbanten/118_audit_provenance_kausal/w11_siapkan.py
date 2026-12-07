# Tahap 118 / w11_siapkan — membuat w11_nn.py dari protokol naskah V6 (Manuskrip_versi6/protokol/01_rerun_jaringan_saraf.py)
# dengan penggantian teks tercatat (masing-masing harus muncul tepat sekali). Model, hiperparameter, seed, split, target: tidak berubah.
# Yang diubah hanya: (1) DATA_DIR boleh V6.10 (uji reproduksi) atau varian kausal w10 (…/kausal/00_data); (2) folder keluaran dari env W11_OUT;
# (3) ablasi opsional tanpa meteo AWS (env W11_TANPA_METEO=1, hanya V6.10); tanpa env itu perilaku identik naskah.
# Jalankan sekali: python w11_siapkan.py
import os, hashlib, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "Manuskrip_versi6", "protokol", "01_rerun_jaringan_saraf.py")
s = open(SRC, encoding="utf-8").read(); h = hashlib.sha256(s.encode()).hexdigest()
GANTI = [
 ('assert _os.path.normcase(_os.environ.get("DATA_DIR", "")) == _os.path.normcase(_os.path.join(_V, "00_data")), "DATA_DIR harus Balai_data_v6_10/00_data"',
  '_DD = _os.path.normpath(_os.environ.get("DATA_DIR", "")); assert _os.path.normcase(_DD) == _os.path.normcase(_os.path.join(_V, "00_data")) or (_os.path.basename(_DD) == "00_data" and _os.path.basename(_os.path.dirname(_DD)) == "kausal"), "w11: DATA_DIR harus V6.10 atau varian kausal w10"'),
 ('OUT = os.path.join(HERE, "hasil", "nn"); os.makedirs(OUT, exist_ok=True)', 'OUT = os.environ["W11_OUT"]; os.makedirs(OUT, exist_ok=True)'),
 # (3) ablasi opsional (W11_TANPA_METEO=1, hanya bersama data V6.10): 9 prediktor meteo AWS dikosongkan sesudah split, sama dengan w10b.
 #     Kosong -> median latih (NaN) -> 0 -> konstan; berlaku untuk vektor 44 prediktor dan kanal jendela suhu/RH/tekanan/angin. Hujan tetap.
 ('df, feats, yr = prepare(site, l_filter=5); tr, va, te = split_idx(df, yr, tgt="mean")',
  'df, feats, yr = prepare(site, l_filter=5); tr, va, te = split_idx(df, yr, tgt="mean")\n'
  '    if os.environ.get("W11_TANPA_METEO") == "1":\n'
  '        assert _os.path.basename(_os.path.dirname(_DD)) != "kausal", "w11: ablasi hanya pada V6.10"\n'
  '        _AWS = ["aws_temp_c", "aws_rh_pct", "aws_pressure_hpa", "aws_wind_speed_ms", "aws_wind_dir_sin", "aws_wind_dir_cos", "aws_temp_delta_60m", "aws_rh_delta_60m", "aws_pressure_delta_60m"]\n'
  '        assert set(_AWS) <= set(feats), "w11: prediktor meteo AWS tidak lengkap"; df[_AWS] = np.nan; log(f"{site}: ablasi tanpa meteo AWS ({len(_AWS)} prediktor)")'),
]
for a, b in GANTI:
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
s = f"# Tahap 118 / w11: dibuat oleh w11_siapkan.py dari Manuskrip_versi6/protokol/01_rerun_jaringan_saraf.py (sha256 {h[:16]}…); jangan disunting langsung.\n" + s
compile(s, "w11_nn.py", "exec"); open(os.path.join(HERE, "w11_nn.py"), "w", encoding="utf-8", newline="").write(s)
json.dump(dict(sumber=os.path.relpath(SRC, ROOT), sha256=h, ganti=GANTI), open(os.path.join(HERE, "w11_asal_skrip.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("ok w11_nn.py")

# Tahap 118 — jalankan seluruh audit (read-only). Log ditulis ke log_w*.txt di folder ini.
# PYTHONDONTWRITEBYTECODE: w9 mengimpor skrip build tahap 100/102; jangan membuat __pycache__ di folder itu.
$ErrorActionPreference = "Stop"; $env:PYTHONDONTWRITEBYTECODE = "1"
Push-Location $PSScriptRoot
try {
    foreach ($s in "w1_audit_versi", "w2_uji_kausal", "w3_uji_kausal_kontrol", "w4_uji_kausal_gbm", "w5_uji_kausal_cv",
                   "w6_arsip_mentah", "w6b_telusur_radiasi", "w6c_sifat_selisih", "w6d_neraca", "w7_uji_hujan", "w8_uji_bias_logger", "w9_uji_potong_v65") {
        Write-Host "== $s"
        python "$s.py" 2>&1 | Tee-Object -FilePath "log_$s.txt"
        if ($LASTEXITCODE -ne 0) { throw "$s gagal (exit $LASTEXITCODE)" }
    }
    # w10: uji sensitivitas F1/F2. Data varian kausal (sementara, ±0,5 GB) ditulis ke %TEMP%\w10_118, bukan ke vault.
    $T = Join-Path $env:TEMP "w10_118"
    python "w10_bangun_kausal.py" $T 2>&1 | Tee-Object -FilePath "log_w10_bangun_kausal.txt"; if ($LASTEXITCODE -ne 0) { throw "w10 gagal" }
    python "w10b_latih.py" (Join-Path $T "kausal\00_data") (Join-Path $T "pred") 2>&1 | Tee-Object -FilePath "log_w10b_latih.txt"; if ($LASTEXITCODE -ne 0) { throw "w10b gagal" }
    # w11: uji F1/F2 jaringan saraf (125 pelatihan, ±2,5 jam CPU; bisa dilanjutkan bila terputus). Jambi dilewati: data kausal identik V6.10.
    python "w11_siapkan.py" 2>&1 | Tee-Object -FilePath "log_w11_siapkan.txt"; if ($LASTEXITCODE -ne 0) { throw "w11_siapkan gagal" }
    $V = "C:\Users\ariff\Documents\Balai_data_v6_10"
    $env:FEATSET = "P2F"; $env:DATA_DIR = (Join-Path $T "kausal\00_data"); $env:CLEARSKY_DIR = "$V\clearsky"; $env:CLP_EKSTRA_DIR = "$V\clp_ekstra"
    $env:W11_OUT = (Join-Path $T "nn_kausal"); $env:PYTHONIOENCODING = "utf-8"
    python -u "w11_nn.py" --situs banten bengkulu jogja kalbar semarang --threads 3 2>&1 | Tee-Object -FilePath "log_w11_nn.txt"; if ($LASTEXITCODE -ne 0) { throw "w11_nn gagal" }
    python "w11b_banding.py" $env:W11_OUT 2>&1 | Tee-Object -FilePath "log_w11b_banding.txt"; if ($LASTEXITCODE -ne 0) { throw "w11b gagal" }
    # w12: ablasi jaringan saraf tanpa 9 prediktor meteo AWS, pada V6.10 (150 pelatihan, ±3 jam CPU). Perbandingan memakai w11b.
    $env:DATA_DIR = "$V\00_data"; $env:W11_TANPA_METEO = "1"; $env:W11_OUT = (Join-Path $T "nn_tanpa_meteo")
    python -u "w11_nn.py" --situs banten bengkulu jambi jogja kalbar semarang --threads 3 2>&1 | Tee-Object -FilePath "log_w12_nn.txt"; if ($LASTEXITCODE -ne 0) { throw "w12 gagal" }
    Remove-Item Env:W11_TANPA_METEO
    python "w11b_banding.py" $env:W11_OUT "w12_banding_tanpa_meteo.json" "banten,bengkulu,jambi,jogja,kalbar,semarang" 2>&1 | Tee-Object -FilePath "log_w12_banding.txt"; if ($LASTEXITCODE -ne 0) { throw "w12 banding gagal" }
} finally { Pop-Location }

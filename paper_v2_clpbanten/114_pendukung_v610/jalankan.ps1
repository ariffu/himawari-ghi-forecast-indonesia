# Tahap 114: peluncur. Pemakaian: pwsh -File jalankan.ps1 <a1|...|a9> [argumen skrip] ; bisa dijalankan ulang (a4 melanjutkan dari preds/, a7 dari CSV keluarannya).
# Angka naskah v6a (Sect. S12-S13): a6 dan a7 satu proses per stasiun, misalnya
#   pwsh -File jalankan.ps1 a6 --situs banten --threads 2
#   pwsh -File jalankan.ps1 a7 --situs banten --threads 2 --tag banten
# lalu a8 (ringkasan Tabel S12) dan a9 (sensitivitas isian GHI Banten).
param([Parameter(Mandatory=$true)][ValidateSet("a1","a2","a3","a4","a5","a6","a7","a8","a9")][string]$kode, [Parameter(ValueFromRemainingArguments=$true)]$sisa)
$V = "C:\Users\ariff\Documents\Balai_data_v6_10"
$env:DATA_DIR = "$V\00_data"; $env:CLEARSKY_DIR = "$V\clearsky"; $env:CLP_EKSTRA_DIR = "$V\clp_ekstra"
$env:FEATSET = "P2F"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$skrip = @{ a1 = "a1_walkforward.py"; a2 = "a2_shap_bengkulu.py"; a3 = "a3_sinyal_sintetis.py"; a4 = "a4_tuning.py"; a5 = "a5_seleksi.py";
            a6 = "a6_walkforward_6situs.py"; a7 = "a7_walkforward_arsitektur.py"; a8 = "a8_ringkas_walkforward.py"; a9 = "a9_sensitivitas_banten.py" }[$kode]
Set-Location $here
python (Join-Path $here $skrip) @sisa
exit $LASTEXITCODE

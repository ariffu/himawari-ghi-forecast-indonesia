@echo off
rem Dijalankan oleh penulis: verifikasi hasil v6a (sekitar 10 menit; b03 tambahan sekitar 25 menit)
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
python -W ignore b01_ulang_bersih.py > ulang\log_b01.txt 2>&1
python -W ignore b02_independen.py > ulang\log_b02.txt 2>&1
python -W ignore b05_audit_waktu_sumber.py > ulang\log_b05.txt 2>&1
python -W ignore b06_cek_naskah.py > ulang\log_b06.txt 2>&1
type ulang\log_b02.txt
type ulang\log_b06.txt
pause

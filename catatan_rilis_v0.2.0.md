Menyertai naskah versi 6a, *Improved Hour-Ahead Solar Irradiance Forecasts at Six Indonesian Stations Based on Himawari-8/9 Cloud Retrievals*. Database versi 6.10 tidak berubah; seluruh kode dan hasil v0.1.0 dipertahankan.

**Ini rilis pra-submission (v0.2.0).** Naskah belum disubmit; versi catatan resmi akan diterbitkan sebagai v1.0.0 setelah diterima.

- **Dikoreksi:** uji walk-forward enam stasiun (Tabel S12) kini memakai origin sebelumnya hanya bila jam targetnya sudah berakhir saat prakiraan pertama blok berikutnya diterbitkan. CLP menaikkan R² pada 30 dari 30 fold-stasiun dan melampaui selisih tiga arsitektur pada 26 di antaranya. Tabel 3: skill terhadap rujukan CP dihitung dari RMSE presisi penuh (Bengkulu 0,154).
- **Ditambahkan:**
  - tahap 114 `a6`–`a9` (walk-forward dengan batas, ringkasan Tabel S12, sensitivitas isian GHI Banten);
  - tahap 118 (pembangunan ulang QC secara kausal dan pelatihan ulang);
  - penaksir GHI Banten berbasis AWS dari tahap 79;
  - `Manuskrip_versi6a/` (jeda CLP tambahan dengan lima seed, strata galat tambahan, pemeriksaan arah angin dan DNI, skrip audit 6 Desember 2026).
- **Metadata:** Prawito Prajitno dan Muhammad Rezza Ferdiansyah ditambahkan sebagai creator, sesuai daftar penulis naskah; kata kunci *source attribution* menggantikan *value of information*.
- **Tidak didistribusikan:** observasi stasiun, database dan model frame, arsip prediksi, model terlatih, arsip ekstraksi, berkas naskah dan skrip yang membangun atau menyuntingnya, berkas berisi jalur penyimpanan pribadi, log.

Rincian ada di `CHANGELOG.md` dan `Manuskrip_versi6a/README.md`.

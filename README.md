# 🏨 Hotel Revenue Analytics: Lisbon & Algarve

Dashboard *revenue management* end-to-end berbasis **data reservasi asli** dari dua hotel di Portugal: sebuah hotel kota di Lisbon dan sebuah resort di Algarve. Datanya mencakup 119 ribu pemesanan dengan tanggal kedatangan Juli 2015 sampai Agustus 2017.

Dashboard ini disusun sebagai alur bertahap di menu samping: **01 Apa yang terjadi → 02 Kenapa → 03 Apa yang akan terjadi → 04 Apa yang harus dilakukan**.

| Level | Pertanyaan | Implementasi |
|---|---|---|
| 📊 **Deskriptif** | Apa yang terjadi? | Pita KPI, **papan reservasi harian** (setiap kotak = satu tanggal kedatangan), omzet per hotel, pola musim, peta negara asal tamu, kanal penjualan, jarak pesan |
| 🔍 **Diagnostik** | Kenapa X tinggi? | Garis waktu investigasi per bulan (kondisi, pemicu, konteks), dekomposisi volume vs harga, regresi logistik pemicu pembatalan, deteksi anomali otomatis |
| 🔮 **Prediktif** | Kalau harga & biaya bulan ini sekian, bulan depan seperti apa? | Prediksi musiman per hotel yang diuji mundur, ditambah simulasi harga, porsi OTA, komisi OTA, dan overbooking (omzet bersih dan risiko tamu tidak kebagian kamar) |
| 🤖 **Preskriptif** | Apa yang harus dilakukan? | Memo keputusan per hotel dan peran, lengkap dengan dampak per bulan, plus agen AI (Claude, *tool use*) yang memanggil sendiri fungsi analisis dan simulasi |

![Ringkasan](docs/ringkasan.png)

## Temuan utama

- **Pembatalan adalah kebocoran terbesar.** 37% pemesanan batal. Nilai kamar yang batal mencapai **€16,7 juta**, dibanding omzet kamar yang terealisasi €26,0 juta.
- **Makin jauh hari memesan, makin sering batal:** 10% untuk pesanan 0–7 hari sebelum tiba, naik sampai 68% untuk pesanan lebih dari setahun sebelumnya.
- **OTA dan riwayat batal adalah pemicu terkuat.** Setelah faktor lain dikontrol (regresi logistik, 104 ribu pemesanan), pemesanan lewat OTA berpeluang batal **4,2×** lebih besar. Tamu langganan berpeluang batal 0,12×, dan setiap permintaan khusus menurunkan peluang batal menjadi 0,48×.
- **Overbooking harus kecil.** Kamar yang benar-benar kosong saat hari kedatangan hanya berasal dari pembatalan ≤7 hari dan tamu yang tidak datang: **6,0%** di hotel kota dan **3,9%** di resort. Pembatalan jauh hari masih bisa dijual ulang.
- **Harga mengikuti permintaan.** Korelasi ADR dengan malam terjual r = +0,63. Karena itu efek harga terhadap permintaan tidak bisa diukur dari data ini: estimasi panelnya +0,12 ± 0,64. Dashboard menyatakan hal ini secara terbuka dan menjadikan elastisitas sebagai asumsi yang bisa diatur.
- **Prediksi omzet bulanan** dengan model musiman × tren meleset rata-rata **±17%**, lebih baik dari baseline naive (26%) dan musiman murni (27%).

## Cara menjalankan

```bash
git clone https://github.com/<username>/hotel-dashboard.git
cd hotel-dashboard
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

> **Windows dengan Smart App Control:** selalu pakai `python -m pip` dan `python -m streamlit`. Kalau `.venv\Scripts\activate` ditolak, jalankan sekali: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned -Force`.

Data (`data/hotels.csv.gz`, 1,3 MB) sudah ikut di repo. Untuk tes jalankan `python -m pytest -q`.

**Agen AI:** isi API key Anthropic di sidebar, atau set `ANTHROPIC_API_KEY`. Di Streamlit Community Cloud, simpan di *Settings → Secrets*. Tanpa key, tab Rekomendasi tetap jalan dalam mode rule-based.

## Metodologi

- **Pembersihan data.** Pemesanan tanpa tamu, harga negatif, dan satu salah ketik €5.400 dibuang. Omzet kamar = ADR × malam menginap untuk pemesanan yang tidak batal.
- **Pembatalan.** Regresi logistik (Newton-Raphson, numpy). Pemesanan deposit *Non Refund* dikeluarkan karena 99% tercatat batal, sebuah anomali yang sudah dikenal di dataset ini (kebanyakan blok kamar agen).
- **Prediksi.** Ada tiga kandidat: naive, musiman (bulan yang sama tahun lalu), dan musiman × rasio tren 3 bulan terakhir. Rasio tren dibatasi 0,75–1,35 karena bulan-bulan awal 2015 masih fase awal data. Semua kandidat diuji walk-forward pada 14 bulan × 2 hotel, dan yang terbaik dipakai otomatis.
- **Skenario.** Permintaan merespons harga dengan elastisitas asumsi (bawaan −0,6). Komisi OTA diasumsikan 15%, bisa diatur, dan tidak ada di data. Overbooking hanya mengisi kamar yang kosong karena pembatalan mendadak dan no-show. Risiko tamu tidak kebagian kamar dihitung dengan pendekatan normal dari variasi bulanan tingkat pembatalan mendadak.
- **Tanpa library kompilasi tambahan.** Regresi ditulis dengan numpy (`src/hotel/stats.py`). Tes membuktikan hasilnya identik dengan statsmodels, sehingga aplikasi tetap jalan di Windows yang memblokir DLL statsmodels/scikit-learn.

## Struktur

```
├── app.py                  # Dashboard Streamlit (5 tab)
├── data/hotels.csv.gz      # Data asli (CC BY 4.0)
├── src/hotel/
│   ├── data.py             # Load & bersihkan
│   ├── analytics.py        # KPI, pembatalan, prediksi, skenario, anomali
│   ├── agent.py            # Agen AI (tool use) + mesin keputusan
│   ├── stats.py            # OLS / logit / ridge dengan numpy
│   └── ui.py               # Tema 'trem Lisbon': navigasi samping, pita KPI, garis waktu, memo
├── tests/test_hotel.py
└── docs/                   # Screenshot
```

## Sumber data & lisensi

Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126. Lisensi **CC BY 4.0**. Salinan CSV diambil dari repositori TidyTuesday (2020-02-11).

Kode: MIT.

![Diagnosis](docs/diagnosis.png)
![Prediksi](docs/prediksi.png)
![Rekomendasi](docs/rekomendasi.png)

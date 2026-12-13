# MBELYS – Demo Streamlit

Demo interaktif untuk presentasi Speech and Audio Processing. Pilih klip kambing dari dataset, dengarkan, lihat waveform dan spektrogramnya, jalankan model yang sudah dilatih, lalu telusuri hasil eksperimen. Tidak butuh mikrofon, internet, atau training ulang.

## Cara menjalankan

Di laptop yang dipakai membuat proyek ini, cukup **double-click `streamlit_demo\run_demo.bat`**. Atau dari PowerShell di folder `goat-audio-classification`:

```powershell
& "$env:USERPROFILE\anaconda3_2\envs\gpuenv\python.exe" -m streamlit run streamlit_demo/app.py
```

Browser membuka `http://localhost:8501`. Hentikan dengan `Ctrl+C`.

**Start pertama butuh sekitar 1–2 menit** (layar menampilkan spinner selama library dan model di-load). Jadi nyalakan sebelum giliran presentasi, jangan saat sudah di depan kelas.

## Di laptop lain

Butuh Python 3.11.

```powershell
python -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install -r streamlit_demo/requirements.txt
.\.venv-demo\Scripts\python.exe -m streamlit run streamlit_demo/app.py
```

Instalasi pertama butuh internet; setelah itu demo jalan offline. Pakai `requirements.txt` di folder ini, bukan yang di root proyek (versi TensorFlow-nya berbeda dari yang menyimpan checkpoint).

```text
goat-audio-classification/
├── goat_bleatings/            dataset (training/ dan testing/)
├── revised_outputs/           models/, artifacts/, results/
├── model_00.ipynb
└── streamlit_demo/
```

Kalau dataset ada di tempat lain, set environment variable `GOAT_DATA_ROOT`.

## Isi tiap halaman

| Halaman | Isinya |
|---|---|
| Project Overview | Latar belakang, tujuan, diagram dua level, jumlah klip per kelas |
| Dataset Explorer | Filter split, level, kelas; audio player, waveform, log-mel, distribusi amplitudo |
| Model Demo | Inferensi langsung: probabilitas Level 1, Level 2 kalau prediksinya Stres, perbandingan 4 model |
| Performance Dashboard | Tiga tab: official split (referensi), recording split (model demo), eksperimen validasi |
| Prediction Analysis | Confusion matrix, metrik per kelas, daftar prediksi benar/salah yang bisa diputar |
| Methodology | Preprocessing, MFCC, normalisasi, layer asli tiap model, konfigurasi training |

## Skrip demo untuk presentasi (sekitar 5 menit)

1. **Project Overview** (30 detik). Tunjuk diagram: Level 2 hanya jalan kalau Level 1 bilang Stres.
2. **Dataset Explorer** (1 menit). Klik *Random clip*, putar audionya, tunjuk garis-garis harmonik di spektrogram.
3. **Model Demo** (2 menit). Klik *Goes to Level 2* lalu *Run Classification*. Ulangi dengan *Stops at Level 1*, kemudian *A mistake* supaya audiens lihat model bisa salah dengan sangat yakin.
4. **Performance Dashboard** (1 menit). Tab official: tunjuk recall Mother-kid separation (0.00 vs 0.76). Pindah ke tab recording untuk hasil end-to-end demo.
5. **Prediction Analysis** (opsional, saat tanya jawab). Filter *Incorrect*, putar salah satu klip.

Sebelum maju: jalankan demo sekali dan klik *Run Classification* di tiap contoh, supaya model sudah ter-load. Cek juga volume speaker.

Tiga tombol contoh itu sengaja dipilih dari hasil test (yang benar diambil dari prediksi paling yakin). Kalau ditanya, bilang apa adanya; pakai *Random clip* untuk menunjukkan kasus acak.

## Hal yang harus diucapkan dengan hati-hati

- Model yang dijalankan di demo dilatih dengan **recording-level split** (train 2.445, val 888, test 799). Angka 2.627 / 668 / 837 adalah **official split**, eksperimen referensi.
- **End-to-end demo: 71,0% / macro-F1 0,651 pada recording split.** Compact CNN Level 1 dilatih ulang dengan konfigurasi dan split yang sama karena checkpoint awal hilang. BiLSTM Level 2 memakai checkpoint asli. Angka 72,0% di notebook adalah hasil run awal.
- Overlap recording di official split disimpulkan dari nama file. Sebut "kemungkinan membuat skor optimistis", jangan "terbukti data leakage".
- Semua hasil dari satu seed (42).
- Compact CNN adalah kandidat terdepan, belum model final yang tervalidasi.
- Persentase di demo adalah output softmax, bukan peluang jawabannya benar.

## Keterbatasan

- GitHub menyertakan Compact CNN Level 1 dan BiLSTM-attention Level 2 untuk inferensi langsung. Perbandingan pipeline lain di dashboard memakai prediksi yang sudah tersimpan. Untuk menjalankan perbandingan langsung, sediakan juga checkpoint pipeline lain beserta artefaknya.
- **Checkpoint `model_00` tidak ada di disk**, jadi CNN original tidak bisa dijalankan; angkanya diambil dari output tersimpan di notebook.
- **Checkpoint eksperimen official split juga sudah tidak ada.** Angkanya disimpan di `data/official_*.csv`, disalin dari file hasil run tersebut sebelum foldernya dihapus. Confusion matrix untuk run itu tidak tersedia. Kalau dosen minta bukti, eksperimennya harus dijalankan ulang.
- YAMNet tidak disertakan (tidak ada checkpoint).
- Model selalu memilih salah satu kelas kambing, termasuk untuk suara yang bukan kambing.

## Struktur kode

```text
streamlit_demo/
├── app.py                  navigasi
├── views/                  satu file per halaman
├── utils/
│   ├── config.py           path, label, daftar model
│   ├── preprocessing.py    sama dengan notebook
│   ├── model_loader.py     load .keras + normalizer
│   ├── inference.py        pipeline dua level
│   ├── data_loader.py      cache data dan hitung metrik
│   ├── visualization.py    chart Plotly
│   ├── ui.py               widget bersama
│   └── warmup.py           load model saat start
├── scripts/
│   ├── build_data.py       membuat data/clips.csv dan data/predictions.npz
│   └── test_app.py         test otomatis
├── data/                   index klip, prediksi tersimpan, hasil referensi
├── assets/                 foto (Wikimedia Commons, CC BY-SA 4.0)
└── screenshots/
```

## Troubleshooting

| Gejala | Solusi |
|---|---|
| `No module named streamlit` / `tensorflow` | Pakai Python dari `gpuenv` (lihat perintah di atas), bukan `python` biasa |
| "Required files are missing" | Pastikan `goat_bleatings/` ada, lalu jalankan `python streamlit_demo/scripts/build_data.py` |
| "Missing checkpoint file(s)" | Salin folder `revised_outputs/` |
| Error saat load model | Versi Keras beda; pasang versi di `requirements.txt` |
| Klik pertama lambat | Normal, model sedang di-load (VGG paling besar, sekitar 42 juta parameter) |
| Port 8501 terpakai | Tambahkan `--server.port 8502` |
| Audio tidak bunyi | Cek volume tab browser dan output suara laptop |
| Perubahan kode di `utils/` tidak muncul | Matikan server lalu jalankan lagi |

## Laporan pengujian

Diuji 10 Desember 2026 di Windows 11, Python 3.11.14, CPU.

`scripts/test_app.py` (Streamlit AppTest), semua lolos:

- keenam halaman terbuka tanpa exception;
- 4.132 klip terindeks, semua file ada, label cocok dengan nama folder, 40 klip acak berhasil dibaca;
- filter Explorer untuk kedua skema split dan ketiga subset, filter kelas Level 2, tombol Random;
- inferensi nyata untuk jalur Level 1 saja, jalur Level 2, dan kasus salah prediksi; hasilnya sama dengan pemanggilan inferensi langsung dan dengan prediksi tersimpan;
- keempat model bisa di-load dan dipakai;
- peringatan muncul kalau klip dipakai saat training;
- angka dashboard cocok dengan tabel referensi, end-to-end 72.0% / 0.664;
- semua kombinasi model dan task di Prediction Analysis;
- checkpoint yang tidak ada menghasilkan error, bukan hasil palsu.

`scripts/build_data.py` memeriksa val macro-F1 terhadap `val_results.csv` dan hasil test terhadap angka acuan demo. Skrip ini memerlukan keenam checkpoint dan cache fitur.

Di browser sungguhan (Microsoft Edge): semua halaman dirender, navigasi sidebar jalan, audio bisa diputar, tidak ada error JavaScript. Screenshot ada di `screenshots/`.

Belum diuji: laptop lain, instalasi dari nol dengan `requirements.txt`, dan tampilan di proyektor kelas.

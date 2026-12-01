# Goat Audio Classification

[`model_00.ipynb`](model_00.ipynb) melatih dan membandingkan tiga pendekatan untuk mengklasifikasikan rekaman mbekan kambing: CNN berbasis MFCC, BiLSTM dengan attention, dan YAMNet dengan pengklasifikasi MLP. Notebook menggunakan dua tingkat klasifikasi: kategori umum di Level 1 dan subkategori `Stres` di Level 2.

## Persiapan

Gunakan **Python 3.13.x 64-bit**, dengan **3.13.2** sebagai versi acuan. Metadata notebook masih mencatat Python 3.10.14 dari sesi lama. Saat membuka notebook, pilih kernel yang berasal dari `.venv` Python 3.13. Di Windows native, TensorFlow yang dipasang di sini berjalan di CPU.

Di PowerShell, jalankan perintah berikut dari folder `goat-audio-classification`:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Pastikan `python --version` menunjukkan 3.13.x sebelum membuat `.venv`. Jika `python` menunjuk ke versi lain dan Python Launcher mengenali versi 3.13, gunakan `py -3.13 -m venv .venv`. Di Linux atau macOS dengan Apple Silicon, jalankan `python3.13 -m venv .venv`, lalu gunakan `.venv/bin/python` sebagai pengganti `.\.venv\Scripts\python.exe`. TensorFlow 2.20.0 tidak menyediakan paket Python 3.13 untuk macOS Intel.

### Siapkan dataset

Dataset tidak disertakan di repositori. Salin dataset `goat_bleatings` ke folder yang sama dengan notebook, dengan susunan berikut:

```text
goat-audio-classification/
├── model_00.ipynb
└── goat_bleatings/
    ├── training/
    │   └── <kategori asli>/*.wav
    └── testing/
        └── <kategori asli>/*.wav
```

Isi `training/` dan `testing/` dengan rekaman yang berbeda. Siapkan delapan folder kategori di setiap split dan isi masing-masing dengan file berekstensi `.wav`. Nama folder harus persis mengikuti kolom **Folder kategori asli** karena notebook memakai nama itu sebagai label.

| Label Level 1 | Folder kategori asli |
| --- | --- |
| `Aktivitas Normal` | `Feed distribution`, `Mother-kid reunion` |
| `Birahi` | `Heat` |
| `Stres` | `Injury or death`, `Social isolation`, `Mother-kid separation`, `Parturition`, `Presence of unknown visitors` |

Di sel konfigurasi path, ubah `BASE_DATASET_PATH` jika dataset berada di lokasi lain. Di macOS dan Linux, gunakan `BASE_DATASET_PATH = "goat_bleatings"` untuk susunan di atas karena nilai bawaan notebook menggunakan pemisah path Windows.

### Jalankan notebook

Di JupyterLab, buka `model_00.ipynb`, pilih kernel Python dari `.venv`, lalu jalankan **Restart Kernel and Run All Cells**. Untuk mengecek kernel yang aktif, jalankan `import sys; print(sys.executable)` di satu sel dan pastikan path-nya mengarah ke `.venv`. Jalankan dari awal karena bagian eksperimen memakai hasil sel sebelumnya dan menggunakan kembali beberapa nama variabel. Bagian YAMNet memerlukan akses internet saat model pertama kali diunduh dari TensorFlow Hub.

## Alur notebook

1. **Impor library dan tetapkan konfigurasi.** Notebook menentukan lokasi `training/` dan `testing/`, sample rate **22.050 Hz**, jumlah koefisien MFCC **40**, serta panjang fitur **87 frame** atau sekitar dua detik.
2. **Eksplorasi audio.** Notebook menampilkan waveform dan spektrogram, menghitung jumlah file dan distribusi durasi tiap kategori, serta merangkum ciri seperti amplitudo, zero-crossing rate, spectral centroid, dan rata-rata MFCC.
3. **Petakan label dan ekstrak fitur.** Notebook mempertahankan label asli sekaligus memetakannya ke tiga kategori umum. Setiap file `.wav` diubah menjadi MFCC. Fitur pendek diberi padding nol di akhir; fitur panjang dipotong ke 87 frame pertama.
4. **Siapkan data untuk training.** `LabelEncoder` mengubah nama label menjadi indeks, lalu `to_categorical` membuat target one-hot. CNN membagi data dari `training/` menjadi 80% train dan 20% validasi, serta menambahkan dimensi kanal sehingga bentuk input per klip menjadi `(40, 87, 1)`. Data dari `testing/` digunakan untuk evaluasi.
5. **Latih CNN dua level.** CNN bergaya VGG memakai empat blok konvolusi dan pooling, diikuti lapisan klasifikasi. Level 1 mempelajari tiga kategori umum. Level 2 dilatih pada klip berlabel `Stres` untuk membedakan lima subkategori, dengan target CNN yang masih memakai indeks encoder delapan kelas asli. Notebook menggunakan Adam, early stopping, penurunan learning rate saat validasi stagnan, dan checkpoint. Evaluasinya menampilkan accuracy, precision, recall, F1-score, dan confusion matrix.
6. **Bandingkan BiLSTM dengan attention.** Notebook mengubah susunan fitur menjadi `(frame waktu, fitur)` agar BiLSTM membaca urutannya. Attention memberi bobot pada frame sebelum klasifikasi. Percobaan Level 1 memakai MFCC saja, lalu MFCC + delta + delta-delta, yang menghasilkan 120 fitur per frame. Percobaan Level 2 memakai fitur gabungan pada subset `Stres`.
7. **Bandingkan YAMNet + MLP.** Notebook membaca audio mono pada **16 kHz** dan menjalankan model YAMNet pralatih dari TensorFlow Hub. Embedding per frame dirata-ratakan menjadi satu vektor 1.024 dimensi per klip. MLP Level 1 memprediksi tiga kategori umum. MLP Level 2 memakai encoder terpisah untuk lima subkategori `Stres`. Bagian ini ditutup dengan evaluasi pada data uji.

## Library yang digunakan

| Library | Peran |
| --- | --- |
| `os` | Membaca folder dataset dan membuat direktori checkpoint. Sudah termasuk Python. |
| NumPy dan pandas | Menyusun fitur audio menjadi array dan merangkum data serta hasil prediksi dalam tabel. |
| librosa | Membaca dan melakukan resampling audio, membuat spektrogram, serta menghitung MFCC dan fitur delta. |
| Matplotlib dan seaborn | Menampilkan waveform, spektrogram, distribusi data, dan confusion matrix. |
| scikit-learn | Mengodekan label, membagi data, dan menghitung metrik klasifikasi. |
| TensorFlow/Keras | Membangun, melatih, mengevaluasi, dan menyimpan CNN, BiLSTM, serta MLP. |
| TensorFlow Hub | Memuat YAMNet pralatih. `tf-keras` dan `setuptools` dipasang untuk kompatibilitas TensorFlow Hub. |
| JupyterLab dan ipykernel | Menjalankan notebook dengan kernel Python dari `.venv`. |

## Hasil dan batas evaluasi

Berikut akurasi dari output yang tersimpan di notebook:

| Percobaan | Level 1 (837 klip) | Level 2 (332 klip `Stres`) |
| --- | --- | --- |
| CNN + MFCC | **85,07%** | **87,95%** |
| BiLSTM + MFCC | 83,99% | Tidak diuji |
| BiLSTM + MFCC, delta, dan delta-delta | 81,48% | 45,78% |
| YAMNet + MLP | 66,79% | 75,60% |

Level 2 diuji dengan memilih klip berdasarkan label aslinya, sehingga angka tersebut tidak mengukur hasil ketika prediksi Level 1 dipakai untuk menentukan klip mana yang masuk Level 2.

Model hanya dilatih memilih kategori kambing. Notebook belum memiliki kelas `bukan kambing` atau detektor mbekan, jadi ucapan manusia bisa mendapat label kambing. Hasil uji klip dataset juga belum mengukur performa pada rekaman YouTube panjang atau audio yang diputar ulang lewat speaker.

### File hasil training

Notebook menyimpan checkpoint berikut di `models/`:

| Percobaan | Level 1 | Level 2 |
| --- | --- | --- |
| CNN | `best_model_lvl1.h5` | `best_model_lvl2.h5` |
| BiLSTM | `best_model_bilstm_lvl1.h5` | `best_model_lvl2_bilstm.h5` |
| YAMNet + MLP | `best_model_lvl1_mlp.h5` | `best_model_lvl2_mlp.h5` |

Notebook menilai model di memori setelah early stopping berdasarkan `val_loss`, sementara checkpoint dipilih berdasarkan `val_accuracy`; keduanya bisa berasal dari epoch berbeda. Kedua percobaan BiLSTM Level 1 memakai nama checkpoint yang sama, jadi percobaan kedua dapat menimpa hasil pertama. Folder dataset, `.venv`, dan checkpoint hasil training diabaikan oleh Git.

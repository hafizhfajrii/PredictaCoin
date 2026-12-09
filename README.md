# PredictaCoin

Sistem Klasifikasi Tren dan Deteksi Anomali Cryptocurrency (BTC & ETH) dengan **Continual Learning**.

---

## 1. Tujuan Proyek

Proyek ini membangun sistem machine learning yang mengklasifikasikan arah tren harga
(Naik / Turun / Stabil) untuk Bitcoin (BTC) dan Ethereum (ETH) dalam horizon 1 jam ke
depan, sekaligus mendeteksi anomali pasar (crash mendadak, pump-and-dump).

Karena pasar cryptocurrency sangat volatil dan pola datanya terus berubah (data drift &
concept drift), sistem ini dirancang dengan pendekatan Continual Learning: model
secara otomatis mengambil data baru, dilatih ulang secara berkala, dan dipantau
performanya agar tetap relevan terhadap kondisi pasar terkini.

## 2. Struktur Direktori

Struktur proyek mengikuti konvensi *Cookiecutter Data Science*:

```
PredictaCoin/
├── .devcontainer/
│   └── devcontainer.json      # Konfigurasi GitHub Codespaces
├── .github/
│   └── workflows/
│       └── ingest.yml         # GitHub Actions: pipeline data tiap jam
├── config/
│   └── config.yaml            # Parameter proyek (threshold label, jadwal retrain, dsb)
├── data/
│   ├── raw/                   # Data mentah hasil fetch dari CoinGecko API
│   │   └── snapshots/         # Respons JSON mentah ber-timestamp tiap run
│   ├── interim/               # Data hasil preprocessing (per coin)
│   ├── processed/             # Data yang sudah dibersihkan & di-label
│   └── external/              # Data pendukung dari sumber lain (jika ada)
├── models/                    # Model hasil training (versi terbaru & histori)
├── notebooks/                 # Notebook eksplorasi (EDA) dan eksperimen
├── src/
│   ├── data/                  # Skrip ingestion & preprocessing data
│   │   ├── ingest_data.py     # Pengumpul data dari CoinGecko API
│   │   ├── preprocess.py      # Pembersihan data mentah
│   │   └── run_pipeline.py    # Menjalankan ingest -> preprocess -> features
│   ├── features/              # Skrip feature engineering (indikator teknikal, dsb)
│   ├── models/                # Skrip training, evaluasi, dan inference
│   └── monitoring/            # Skrip pemantauan drift & performa model
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

## 3. Cara Menjalankan via GitHub Codespaces

1. Buka repositori PredictaCoin di GitHub.
2. Klik tombol "<> Code" berwarna hijau di bagian atas halaman.
3. Pindah ke tab "Codespaces", lalu pilih "Create codespace on main".
4. Tunggu hingga proses inisialisasi environment selesai.
5. Buat file baru bernama .env di root folder proyek untuk menyimpan API key.
6. Tambahkan baris berikut ke dalam file .env: COINGECKO_API_KEY=<api_key>.
7. Jalankan python src/data/ingest_data.py di terminal untuk memastikan koneksi ke CoinGecko API berjalan dan data BTC/ETH berhasil ditarik.

## 4. Strategi Branching (GitHub Flow)

Proyek ini menerapkan **GitHub Flow**:

1. Branch `main` selalu dalam kondisi stabil dan dapat dijalankan.
2. Setiap eksperimen atau fitur baru dikerjakan di branch terpisah
3. Perubahan di-commit secara bertahap dengan pesan commit yang jelas.
4. Setelah selesai dan divalidasi, branch didorong ke GitHub dan dibuka **Pull Request** ke `main`.
5. Pull Request direview sebelum di-merge ke `main`.
6. Branch fitur dihapus setelah merge untuk menjaga kebersihan repositori.

## 5. LK-04: Pengumpulan Data dan Prapemrosesan

Bagian ini menjelaskan cara menjalankan skrip pengumpul data dan prapemrosesan.

### 5.1. Persiapan

1. Gunakan GitHub Codespaces (Python 3.11, lihat bagian 3) atau Python 3.11 lokal.
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Pastikan file `.env` berisi `COINGECKO_API_KEY=<api_key>` (CoinGecko Demo API key).

### 5.2. Cara Menjalankan

Jalankan dari root proyek.

```bash
# Pengumpulan data -> data/raw/
python src/data/ingest_data.py

# Prapemrosesan -> data/interim/
python src/data/preprocess.py

# Semua tahap sekaligus (ingest -> preprocess -> features)
python src/data/run_pipeline.py
```

Opsi tambahan `ingest_data.py`:

| Opsi | Fungsi |
|------|--------|
| `--coins bitcoin` | Hanya ambil coin tertentu |
| `--days 7` | Ambil jumlah hari tertentu |
| `--no-snapshot` | Tidak menyimpan snapshot JSON |

### 5.3. Cara Kerja Pengumpulan Data (`ingest_data.py`)

- **Sumber:** CoinGecko API `/coins/{id}/market_chart` (harga, market cap, volume; per jam).
- **Berkala:** run pertama mengambil 90 hari (backfill), run berikutnya 2 hari terakhir (incremental).
  Skrip dijalankan otomatis tiap jam oleh GitHub Actions (`.github/workflows/ingest.yml`).
- **Tidak menimpa data lama:** data baru ditambahkan ke file bulanan dan duplikat dibuang berdasarkan
  `(coin_id, timestamp)`. Setiap run juga menyimpan snapshot JSON mentah dengan timestamp pada nama file
  (`data/raw/snapshots/{coin}_{YYYYMMDDTHHMMSSZ}.json`).
- **Penanganan error:** timeout, koneksi putus, HTTP 429/5xx, dan respons bukan JSON di-retry hingga 5 kali
  dengan exponential backoff. HTTP 401/403/404 gagal langsung dengan pesan jelas. Respons kosong ditolak.

### 5.4. Prapemrosesan (`preprocess.py`)

Data berupa time series numerik, sehingga langkahnya berfokus pada missing values dan outlier:

1. Gabungkan semua file bulanan dan seragamkan timestamp (UTC, jam penuh).
2. Hapus duplikat `(coin_id, timestamp)`.
3. Nilai tidak valid (inf, harga <= 0, market cap/volume negatif) dijadikan missing.
4. Reindex ke deret jam lengkap, isi gap dengan forward-fill maksimal 3 jam (ditandai `is_gap_filled`).
5. Tandai outlier dengan robust z-score (kolom `is_outlier`), tidak dibuang karena crash/pump adalah sinyal.
6. Validasi skema dan rentang nilai dengan `pandera`.

### 5.5. Contoh Output

Log pengumpulan data (dipotong):

```
2026-10-27 06:23:42 [INFO] [INCREMENTAL] bitcoin: days=2
2026-10-27 06:23:42 [INFO]   status OK, 48 titik, 2026-10-25 07:00:00+00:00 s/d 2026-10-27 06:00:00+00:00
2026-10-27 06:23:42 [INFO]   snapshot -> data/raw/snapshots/bitcoin_20261027T062342Z.json
2026-10-27 06:23:42 [INFO]   -> data/raw/bitcoin/2026-10.parquet (631 baris)
2026-10-27 06:23:45 [INFO] bitcoin: raw=2510 -> dedup=2510 -> final=2510 | tidak valid=0, gap terisi=0, gap tak terisi=0, outlier=41
```

Pengujian dua kali run berurutan: jumlah baris `data/raw/bitcoin/2026-10.parquet` tetap 631 dengan 0 duplikat,
dan snapshot bertambah tanpa menghapus yang lama.

### 5.6. Pemecahan Masalah

| Pesan | Solusi |
|-------|--------|
| `COINGECKO_API_KEY tidak ditemukan` | Buat file `.env` (lihat bagian 3 dan 5.1) |
| `HTTP 401/403` | API key salah |
| `[retry n/5] ... HTTP 429` | Rate limit, skrip menunggu otomatis |
| `Tidak ada data raw untuk ...` | Jalankan `ingest_data.py` dulu |

## 6. LK-05: Data Versioning dengan DVC

**Mengapa data perlu diversioning.** Pada Continual Learning, data bertambah tiap jam dan model dilatih
ulang berkala. Tanpa catatan versi data, training tidak bisa diulang dan dua model tidak bisa dibandingkan
secara adil. Dengan DVC, setiap model dapat mencatat versi datanya (tag `data-vX.Y.Z`) sehingga dataset
yang persis sama dapat dikembalikan kapan saja (reproduksibilitas), dan setiap perubahan data tercatat
dengan hash (audit). Git hanya menyimpan file penunjuk `.dvc` (sekitar 100 byte), bukan data besarnya.

**Data yang dilacak.** `data/raw/` dikelola pipeline GitHub Actions (commit tiap jam), jadi tidak dilacak
langsung. `export_dataset.py` menggabungkan data mentah BTC dan ETH (hasil LK-04) menjadi
`data/dvc/dataset_raw.parquet` yang dilacak DVC.

**Persiapan (sekali saja).**

```bash
pip install "dvc>=3.0"
dvc init
dvc remote add -d penyimpanan $HOME/dvc-storage
```

**Alur menambah versi data baru.**

```bash
python src/data/ingest_data.py          # ambil data terbaru
python src/data/export_dataset.py       # ekspor dataset gabungan
dvc status                              # perubahan terdeteksi (modified)
dvc add data/dvc/dataset_raw.parquet    # hash di file .dvc berubah
git add data/dvc/dataset_raw.parquet.dvc
git commit -m "data: dataset versi baru"
git tag data-v1.0.1                     # PATCH: data bertambah, skema tetap
dvc push                                # kirim data ke remote
```

**Hasil simulasi dua versi.**

| | Versi 1 (`data-v1.0.0`) | Versi 2 (`data-v1.0.1`) |
|---|---|---|
| Hash `md5` | `e90f7ae6...` | `3381a186...` |
| Total baris | 5.086 | 5.090 |

```bash
dvc diff data-v1.0.0 data-v1.0.1 --show-hash
# Modified:
#     e90f7ae6..3381a186  data/dvc/dataset_raw.parquet
```

Kembali ke versi lama: `git checkout data-v1.0.0 -- data/dvc/dataset_raw.parquet.dvc` lalu `dvc checkout`.

**Catatan.** Remote saat ini folder lokal di luar repositori. Untuk storage eksternal (S3, GCP, MinIO),
cukup ganti URL remote dengan `dvc remote modify`; alur di atas tidak berubah.

## 7. LK-06: Eksperimen ML dengan MLflow

Model klasifikasi tren (Naik / Turun / Stabil) dilatih dan dicatat dengan MLflow (parameter, metrik, model).

Data: snapshot fitur `data/dvc/features_train.parquet` (DVC, tag `data-v1.1.0`, 5.326 baris, 21 fitur).

Evaluasi: split kronologis 80:20 dan walk-forward CV, metrik utama F1-macro karena kelas Stabil dominan.

**Cara menjalankan** (dari root proyek):

```bash
pip install -r requirements-train.txt
bash src/models/run_experiments.sh data-v1.1.0                        # 6 eksperimen
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000         # dashboard
python src/models/register_best.py                                    # daftar model terbaik
```

**Hasil:**

| Run | cv_f1_macro | test_f1_macro |
|---|---|---|
| baseline-dummy | 0,2416 | 0,2339 |
| lr-c1.0 | 0,3051 | 0,2875 |
| lr-c0.1-balanced | 0,3895 | 0,3786 |
| xgb-100-d3-lr0.1 | 0,3497 | 0,3190 |
| xgb-200-d4-lr0.05 | 0,3654 | 0,3168 |
| **xgb-300-d6-lr0.03-balanced** | **0,4016** | **0,3928** |

**Model terbaik** (dipilih dari `cv_f1_macro`): XGBoost `n_estimators=300`, `max_depth=6`,
`learning_rate=0.03`, `class_weight=balanced`. Terdaftar di Model Registry sebagai
`predictacoin-trend-classifier` (alias `champion`); metadata di `models/best_model.json`.

**Reproduksibilitas:** seed 42, versi data (tag dan md5), dan git commit dicatat di tiap run.
`mlflow.db` dan `mlartifacts/` tidak di-commit; jalankan ulang `run_experiments.sh` pada data `data-v1.1.0`.

## 8. LK-07: Model Registry dan Kesiapan Inferensi

Model terdaftar di MLflow Model Registry sebagai `predictacoin-trend-xgb`. Versi yang saat ini
**aktif untuk inferensi adalah v2 (Production)**.

| Versi | Parameter | CV F1-macro | Uji F1-macro | Selisih latih-uji | Stage |
|---|---|---|---|---|---|
| v1 | XGBoost, max_depth=6 | 0,4016 | 0,3928 | 0,546 | Staging |
| **v2** | XGBoost, max_depth=4 | **0,4049** | **0,4083** | **0,314** | **Production** |

Parameter lain sama (`n_estimators=300`, `learning_rate=0.03`, `class_weight=balanced`, data `data-v1.1.0`).
**Alasan memilih v2:** F1 validasi dan uji lebih tinggi, serta selisih latih-uji jauh lebih kecil sehingga
overfitting berkurang. Selisih CV-nya kecil (0,003, di bawah simpangan baku sekitar 0,03), jadi alasan
utamanya adalah overfitting yang berkurang.

**Cara menjalankan** (dari root proyek):

```bash
python src/models/registry_tool.py register --run-name xgb-300-d4-lr0.03-balanced   # daftar versi
python src/models/registry_tool.py compare                                          # bandingkan versi
python src/models/registry_tool.py promote --version 2 --stage Production           # transisi stage
python src/models/registry_tool.py verify                                           # uji inferensi
python src/models/registry_tool.py export --reason "..."                            # ekspor + metadata
```

**Memuat model Production untuk inferensi:**

```python
import mlflow

model = mlflow.pyfunc.load_model("models:/predictacoin-trend-xgb@production")
```

**Metadata dan DVC:** `models/production_model.yaml` mencatat versi model, run, parameter, metrik, versi data
(tag dan md5), commit, dan alasan pemilihan. File model dilacak DVC lewat `models/production.dvc`
(ambil dengan `dvc pull`), sehingga model, data (`data-v1.1.0`), dan kode saling terhubung.

**Catatan:** stage pada MLflow 3.x sudah deprecated, jadi transisi dicatat sebagai stage sekaligus alias
(`staging`, `production`).

## 9. LK-09: Orkestrasi Layanan ML dengan Docker Compose

Seluruh sistem (tracking server, pelatihan awal, dan API inferensi) dijalankan dengan satu perintah.
Prasyarat: Docker dengan Compose v2 dan file `data/processed/features.parquet` di repositori.

```bash
docker compose up -d --build
```

| Layanan | Fungsi | Port |
|---|---|---|
| `mlflow-server` | Tracking server dan Model Registry; data tersimpan di volume `mlflow-data` | 5000 |
| `trainer` | Tugas sekali jalan: melatih dan mendaftarkan model (dilewati bila model sudah ada) | - |
| `api` | API inferensi FastAPI; menarik model `production` dari `mlflow-server` | 8000 |

Ketiganya berada pada jaringan bridge `mlops-net` sehingga saling memanggil lewat nama layanan
(mis. `http://mlflow-server:5000`). Urutan start diatur `depends_on`: `mlflow-server` sehat, lalu `trainer`
selesai sukses, baru `api`. Batas CPU dan memori tiap layanan ada di `docker-compose.yaml`.

**Verifikasi:**

```bash
docker compose ps -a                      # status layanan (trainer: Exited 0)
curl http://localhost:8000/health         # status API dan model
curl http://localhost:8000/model-info     # versi model dan alamat tracking server
curl http://localhost:8000/predict/latest # prediksi untuk data terbaru
```

MLflow UI dapat dibuka di `http://localhost:5000` (Codespaces: tab Ports, port 5000).

**Menghentikan:** `docker compose down` (data model tetap di volume) atau `docker compose down -v`
(hapus juga volume). Port dapat diganti dengan menyalin `.env.example` menjadi `.env`.

## 10. LK-10: Model Serving dan Simulasi Scaling

Model `predictacoin-trend-xgb` (alias `production`) dilayani sebagai REST API dengan MLflow Models.
Tiga replika kontainer berada di belakang satu gateway nginx yang membagi permintaan ke semua replika.

```
klien  ->  gateway :8080  ->  model-serve (replika 1, 2, 3)  [jaringan mlops-net]
```

**1. Serving lokal (uji cepat, tanpa Docker):**

```bash
pip install -r requirements-api.txt
export MLFLOW_TRACKING_URI=http://localhost:5000          # mlflow-server dari LK-09 harus berjalan
mlflow models serve -m "models:/predictacoin-trend-xgb@production" -p 5001 --env-manager local
```

**2. Bangun image serving dan jalankan tiga replika:**

```bash
bash serving/build_image.sh  
python serving/patch_compose.py         
export COMPOSE_PROFILES=serving
docker compose up -d
docker compose ps
```

**3. Akses endpoint** (lewat gateway, port 8080):

```bash
python serving/make_payload.py                    # payload dari data terbaru -> serving/payload.json
curl -X POST http://localhost:8080/invocations \
  -H "Content-Type: application/json" -d @serving/payload.json
```

Respons berupa `{"predictions": [2, 0]}` (contoh) dengan indeks kelas `0 = Naik`, `1 = Turun`, `2 = Stabil`.
Endpoint kesehatan: `/ping` (replika) dan `/gateway-health` (gateway). Pembagian beban dapat dilihat
dari header `X-Served-By`: `bash serving/smoke_test.sh 30`.

**4. Menambah atau mengurangi replika secara dinamis** (tanpa mengubah file dan tanpa restart gateway):

```bash
docker compose up -d --scale model-serve=5
docker compose up -d --scale model-serve=3
```

Bila model `production` berganti, jalankan ulang `bash serving/build_image.sh` lalu
`docker compose up -d --force-recreate model-serve`.

## 11. LK-11: Observabilitas dengan Prometheus dan Grafana

Replika model-serve menyediakan endpoint `/metrics`, Prometheus mengambilnya tiap 5 detik, dan Grafana
menampilkannya pada dashboard **PredictaCoin: Observabilitas Model ML**.

```
klien -> gateway :8080 -> model-serve (3 replika, /metrics) <- Prometheus :9090 <- Grafana :3000
```

**Menjalankan** (prasyarat: LK-10, yaitu image `predictacoin-model-serve` dan layanan `model-serve`):

```bash
python serving/make_reference.py
python monitoring/patch_compose.py
export COMPOSE_PROFILES=serving
docker compose up -d --force-recreate model-serve
docker compose up -d
docker compose ps
```

**Akses:** Grafana `http://localhost:3000` (langsung menampilkan dashboard; login admin / admin untuk
mengubah) dan Prometheus `http://localhost:9090` (menu Status, Targets, dan Alerts).

**Simulasi beban** (terminal terpisah, amati dashboard):

```bash
python serving/load_generator.py --mode normal --rps 10 --duration 120   # kondisi sehat
python serving/load_generator.py --mode drift  --rps 10 --duration 150   # data bergeser (drift)
```

**Metrik pada dashboard:**

| Kelompok | Metrik |
|---|---|
| Operasional | latensi p50 / p95 / p99, throughput (req/s) total dan per replika, error rate, replika aktif |
| Resource | CPU (core) dan memori (MB) per replika terhadap batas 0,5 core dan 768 MB |
| Model | distribusi kelas prediksi, rata-rata keyakinan prediksi |
| Drift | PSI tiap fitur terhadap data latih (di bawah 0,1 stabil, 0,1 sampai 0,25 dipantau, di atas 0,25 drift) |

Peringatan `ModelDriftDetected` aktif bila PSI tertinggi melewati 0,25 selama 30 detik. Metrik ini tidak
mengukur akurasi (label tidak tersedia saat serving); drift dan pergeseran prediksi dipakai sebagai
indikator dini penurunan model.

## 12. Lisensi

Proyek ini menggunakan lisensi **MIT**

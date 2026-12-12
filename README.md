# Komodo ML Platform

Django platform untuk dataset management, eksperimen regresi, optimasi hiperparameter menggunakan Komodo Mlipir, penyimpanan model, dan prediksi.

## Fitur
- Dataset CSV/XLSX dengan tag.
- Model regresi: Random Forest, Decision Tree, SVR, Gradient Boosting, Extra Trees, KNN, Ridge, Lasso, ElasticNet.
- Optimasi KMA saja.
- Training queue berbasis PostgreSQL (`select_for_update(skip_locked=True)`), tanpa Celery dan Redis.
- Model versioning dan penyimpanan Joblib.
- Prediksi melalui UI dan REST API.

## Prasyarat
- Python 3.11+
- PostgreSQL 14+
- (Opsional) virtualenv

## Instalasi

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env
```

Buat database PostgreSQL `komodo_ml`, lalu atur environment variables sesuai `.env.example`. Django settings membaca environment variables OS; untuk development bisa export variabel atau gunakan `direnv`/shell.

```bash
export DB_NAME=komodo_ml
export DB_USER=postgres
export DB_PASSWORD=postgres
export DB_HOST=127.0.0.1
export DB_PORT=5432

python manage.py makemigrations core
python manage.py migrate
python manage.py createsuperuser
python manage.py runserver
```

Login di `/accounts/login/`.

## Menjalankan training

Buka eksperimen, masukkan ke antrean, lalu di terminal lain jalankan:

```bash
python manage.py run_training_worker
```

Untuk memproses satu job saja:

```bash
python manage.py run_training_worker --once
```

Worker sebaiknya dijalankan sebagai service systemd/Supervisor di server. Jalankan satu worker dahulu. Bila ingin beberapa worker, PostgreSQL `skip_locked` mencegah dua worker mengunci job pending yang sama. Untuk production, tambahkan mekanisme pemulihan job stale (worker mati ketika status sudah running), logging, retry policy, batas ukuran upload, dan otorisasi akses.

### Memakai GPU Hostinger terpisah lewat Chidori

Kode aplikasi, database, dan dataset tetap berada di VPS. Chidori meneruskan operasi CUDA dari proses worker VPS ke server GPU; server GPU tidak perlu menyimpan proyek ini. Pasang `chidori-gpu` di server GPU, pastikan driver NVIDIA, CUDA Toolkit (`nvcc`), `gcc`, dan `libzstd-dev` tersedia, lalu jalankan:

```bash
chidori serve --port 43211
```

Batasi firewall port `43211` agar hanya menerima koneksi dari IP VPS. Di VPS, isi `.env`:

```env
REMOTE_GPU_ENABLED=1
REMOTE_GPU_HOST=IP_ATAU_HOST_GPU
REMOTE_GPU_PORT=43211
KMA_WORKER_MAX_CONCURRENT=1
```

Lalu build ulang dan jalankan worker:

```bash
docker compose up -d --build worker
docker compose logs -f worker
```

Image worker memasang `chidori-gpu` dan build PyTorch CUDA 12.6, lalu menjalankan perintah Django melalui klien Chidori. Worker gagal mulai jika GPU jarak jauh tidak terdeteksi. Pada implementasi saat ini Linear, Polynomial, dan Ridge menggunakan estimator PyTorch yang bisa memakai GPU. SVR dan Random Forest tetap memakai scikit-learn di CPU kecuali backend cuML yang kompatibel tersedia. Chidori adalah dependensi proprietary; tinjau lisensi dan dokumentasinya sebelum penggunaan production.

## API
Semua endpoint API memerlukan autentikasi karena DRF default `IsAuthenticated`.

- `GET /api/datasets/`
- `GET|POST /api/experiments/`
- `GET /api/jobs/<id>/`
- `POST /api/models/<version_id>/predict/`

Contoh payload prediksi:

```json
{
  "records": [
    {"feature_a": 12, "feature_b": "Jakarta"},
    {"feature_a": 18, "feature_b": "Surabaya"}
  ]
}
```

## Catatan metodologi KMA — WAJIB DIBACA

`core/services/kma.py` adalah implementasi Python mandiri yang mengadaptasi mekanisme populasi big male, female, dan small male/mlipir sebagaimana dijelaskan dalam publikasi KMA. Ini **bukan** kode resmi penulis dan belum diklaim identik secara numerik dengan MATLAB reference implementation.

Untuk tesis, sebelum menyatakan bahwa implementasi ini adalah KMA asli, validasi rumus gerakan, parameter, pembagian populasi, adaptasi populasi, dan kriteria berhenti terhadap:
- Suyanto, S., Ariyanto, A. A., & Ariyanto, A. F. (2022). *Komodo Mlipir Algorithm*. Applied Soft Computing, 114, 108043. https://doi.org/10.1016/j.asoc.2021.108043
- Kode sumber penulis: https://suyanto.staff.telkomuniversity.ac.id/komodo-mlipir-algorithm/

Optimasi fitness menggunakan cross-validation RMSE pada data training. Data testing dipisahkan sebelum optimasi dan hanya dipakai untuk evaluasi akhir. Jangan memilih model berdasarkan skor test set.

## Batasan awal
- Preview dataset saat ini dibatasi pada tampilan sederhana.
- Kolom target harus numerik untuk regresi.
- KMA search space saat ini berisi parameter numerik/kategori dari registry.
- Penanganan dataset besar, autentikasi per-object, audit log, deployment model serving, serta pemulihan job worker perlu ditambahkan sebelum production.
- Jangan load file Joblib dari sumber tidak tepercaya; pickle/joblib dapat mengeksekusi kode saat diload.

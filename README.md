# Deteksi Hewan dan Penghitung Hewan (*Animal Detection and Counting Using Deep Learning*)

**Tugas UAS Praktikum Visi Komputer — Kelompok 4**
- **M. Anis Fathin** (`2408107010045`)
- **Khalish Aufa** (`2408107010068`)
- **Muhammad Al-Hadziq Tarmizi** (`2108107010022`)

---

## Cara Menjalankan Proyek di Laptop Lain

Folder ini sudah berisi **notebook lengkap**, **dataset**, **gambar demo**, **bobot model hasil training** (`models/best_animal_detector.pt`), dan **log hasil evaluasi** sehingga Anda **tidak perlu training ulang** saat menjalankan atau mempresentasikan proyek.

### 1. Ekstrak & Buka Folder Proyek
1. Ekstrak `uas_prakviskom.zip`.
2. Buka folder `uas_prakviskom` di terminal (PowerShell / Command Prompt) atau VS Code.

### 2. Buat Virtual Environment Baru (`.venv`)
> Catatan: `.venv` sengaja tidak ikut dikemas karena ukuran besar (~3.8 GB) dan spesifik terhadap mesin/driver masing-masing laptop.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install PyTorch & Dependensi Proyek
Pilih salah satu sesuai spesifikasi laptop Anda:

- **Opsi A — Laptop dengan GPU NVIDIA (CUDA):**
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
  ```
  *(Atau cek index CUDA yang cocok di https://pytorch.org/get-started/locally/ seperti `cu124`/`cu128`/`cu130`)*

- **Opsi B — Laptop tanpa GPU NVIDIA (Mode CPU):**
  ```bash
  pip install torch torchvision
  ```

Setelah PyTorch terpasang, install seluruh library lainnya:
```bash
pip install -r requirements.txt
```

### 4. Daftarkan Kernel Jupyter
```bash
python -m ipykernel install --user --name uas-prak-viskom --display-name "Python (.venv - UAS Viskom)"
```

### 5. Jalankan Notebook
1. Buka file `UAS_Deteksi_dan_Penghitung_Hewan_Kelompok4.ipynb` di VS Code atau Jupyter Lab (`jupyter lab`).
2. Pilih kernel **`Python (.venv - UAS Viskom)`**.
3. Pastikan konfigurasi di Cell 1.2 tetap `SKIP_TRAINING_IF_EXISTS = True` agar notebook langsung memakai model tersimpan di `models/best_animal_detector.pt` tanpa training ulang.
4. Untuk uji cepat saat presentasi, Anda cukup menjalankan **Cell 1.1**, **Cell 1.2**, **Cell 5.1**, lalu **Cell 7.3 (*Live Demo*)** (atau klik *Run All* untuk melihat seluruh alur dari awal).

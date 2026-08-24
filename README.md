# 🌌 Multi-Dimensional Spatial Vision & Hand Tracking System

Sistem Computer Vision interaktif berbasis **Python**, **OpenCV**, dan **Google MediaPipe Tasks Hand Landmarker** yang dilengkapi dengan **4 Mode Spektakuler** (Spatial Optical Filter, Dynamic Particles & Rasengan, Avatar 4 Elemental Bending, dan Black Hole Singularity).

---

## 🚀 Panduan Instalasi & Setup Cepat (Setelah Clone dari GitHub)

### 1. Prasyarat Sistem
* **Python**: Python 3.9 s/d 3.12+ terinstal di laptop/komputer.
* **Webcam**: Kamera laptop atau webcam USB.

---

### 2. Langkah-Langkah Menjalankan

#### **Langkah 1: Clone Repository & Masuk ke Folder**
```bash
git clone <URL_REPOSITORY_ANDA>
cd hand-tracking
```

#### **Langkah 2: (Opsional tapi Disarankan) Buat Virtual Environment**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / MacOS
python3 -m venv venv
source venv/bin/activate
```

#### **Langkah 3: Install Dependensi**
```bash
pip install -r requirements.txt
```

#### **Langkah 4: Jalankan Aplikasi**
```bash
python main.py
```
> 💡 *Catatan:* Saat pertama kali dijalankan, sistem akan **mengunduh model resmi MediaPipe `hand_landmarker.task` secara otomatis (~7.8 MB)** jika belum ada di folder.

---

## 🎮 Kontrol Keyboard

| Tombol | Fungsi |
| :---: | :--- |
| **`TAB` / `m` / `p`** | **Ganti Mode** (Spatial $\leftrightarrow$ Particles $\leftrightarrow$ Avatar $\leftrightarrow$ Black Hole) |
| **`f`** | **Toggle Layar Penuh (Fullscreen)** |
| **`q`** | **Keluar dari Aplikasi** |

---

## 🌟 Daftar 4 Mode & Interaksi Gestur

### 🪟 1. `MODE 1: SPATIAL VISION`
* **16 Filter Visual**: Neon Edge, Thermal Heatmap, Pixelate, Invert, Matrix, Synthwave, Solarize, Sepia, Night Vision, X-Ray, Amber, Rainbow, Sketch, dll.
* **Cubit 1 Tangan (Jempol-Telunjuk)**: Ganti efek filter visual.
* **Cubit 2 Tangan Serentak (Jempol-Telunjuk)**: Tambah layer jembatan antar-tangan ($1 \to 5$).
* **Cubit Jempol-Kelingking**: Toggle Mode Pisah 2 Layer Independen / Jembatan Nyambung.
* **Gestur Love Korea (💖)**: Memunculkan animasi heart merah berpendar.

### 🌌 2. `MODE 2: DYNAMIC PARTICLES`
* **850 Partikel Elektrik Monokromatik**.
* **Telunjuk Menunjuk**: Mengeluarkan **Rasengan Cakra Raksasa (螺旋丸)** di ujung jari telunjuk.
* **Dua Tangan Dimiringkan**: Mengendalikan **Setir Galaksi 360°** dengan akselerasi halus.
* **Buka Kepalan Tangan**: Memicu **Supernova Radial Shockwave Burst** tanpa teleportasi.

### ⚡🔥 3. `MODE 3: AVATAR ELEMENTAL BENDING`
* ☝️ **1 Jari**: ⚡ **Petir (Chidori)** (Sambaran kilat fraktal & spark tegangan tinggi).
* ✌️ **2 Jari**: 🔥 **Api (Inferno)** (Partikel api fluida dengan gaya apung naik).
* 🖖 **3 Jari**: ❄️ **Es (Cryomancy)** (Kristal es heksagonal & kabut dingin).
* 🖐️ **4/5 Jari**: 🌪️ **Angin (Rasenshuriken)** (Cakram shuriken angin 4-bilah berputar & gelombang kejut).
* 👐 **Fusi 2 Tangan**: Dekatkan kedua tangan ($< 180$ px) untuk memicu fusi dahsyat (`Fire Tornado`, `Plasma Overload`, `Thermal Steam`, `Thunder Hurricane`).

### 🕳️🪐 4. `MODE 4: BLACK HOLE SINGULARITY`
* **Real Gravitational Lensing**: Distorsi optik video kamera nyata (*Einstein Ring Remap*) mengitari lubang hitam.
* **Piringan Akresi Relativistik**: 420 partikel gas kosmik berputar dengan efek *Doppler Beaming*.
* **Relativistic Polar Jets**: Semburan berkas plasma energi tinggi dari kutub singularitas.
* ✊ **Kepalan Tangan**: Gravitational Collapse (penyedotan ekstrem).
* 🖐️ **Buka Tangan**: `💥 HAWKING RADIATION SUPERNOVA BURST!`.
* 👐 **Dua Tangan**: `🌌 BINARY BLACK HOLES: LIGO GRAVITATIONAL WAVES`.

---

## 🗂️ Arsitektur Kode Modular

```text
hand-tracking/
├── core/
│   ├── config.py           # Konfigurasi konstanta, path model, resolusi default
│   ├── tracker.py          # HandTracker & inisialisasi MediaPipe Tasks
│   └── ui.py               # Minimalist HUD (FPS & Mode Name), draw_korean_heart
├── modes/
│   ├── mode_spatial.py     # MODE 1: Filter Visual & Poligon Layer
│   ├── mode_particles.py   # MODE 2: Partikel Elektrik, Rasengan & Setir Galaksi
│   ├── mode_avatar.py      # MODE 3: Avatar 4 Elemen & Fusi
│   └── mode_blackhole.py   # MODE 4: Lubang Hitam & Distorsi Ruang-Waktu
├── hand_landmarker.task    # Model MediaPipe
├── requirements.txt        # Daftar dependensi Python
└── main.py                 # File Utama Ringkas (< 95 baris) sebagai Orchestrator
```
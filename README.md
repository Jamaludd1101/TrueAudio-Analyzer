# TrueAudio Analyzer

<p align="center">
  <img src="assets/icon.png" alt="Logo TrueAudio Analyzer" width="128">
</p>

<p align="center">
  Aplikasi desktop Windows untuk menganalisis kualitas dan autentisitas berkas audio.
</p>

![Tampilan TrueAudio Analyzer](assets/screenshot.png)

## Tentang Aplikasi

**TrueAudio Analyzer** adalah aplikasi berbasis PyQt6 yang membantu memeriksa
berkas audio secara visual dan teknis. Aplikasi dapat mendeteksi audio yang
diduga hasil transcode, menampilkan spektrogram frekuensi, serta menilai
parameter seperti cutoff frekuensi, Dynamic Range (DR), True Peak, dan ukuran
berkas.

## Fitur Utama

- Menambah satu atau beberapa berkas audio sekaligus.
- Mendukung pemindaian seluruh folder berisi berkas audio.
- Menentukan status **GENUINE**, **SUSPICIOUS**, atau status terkait pada hasil analisis.
- Menampilkan tabel metadata seperti format, bitrate, bit depth, dan sample rate.
- Menampilkan spektrogram waktu-frekuensi beserta skala amplitudo.
- Mengaktifkan atau menonaktifkan garis cutoff pada grafik.
- Mengubah resolusi FFT untuk analisis spektrum.
- Mengatur volume dan menampilkan lokasi berkas audio.
- Mengekspor laporan analisis.
- Mendukung pencarian ulang dan filter tampilan pada daftar hasil.

## Format Audio

Format yang dapat dibaca bergantung pada decoder bawaan, pustaka Python, dan
FFmpeg yang tersedia pada sistem. FLAC, WAV, dan AIFF dapat dibaca secara
native, sedangkan MP3 dan M4A dapat menggunakan FFmpeg sebagai decoder cadangan.

## Persyaratan

- Windows 10 atau Windows 11.
- Python 3.10 atau lebih baru untuk menjalankan dari sumber.
- FFmpeg opsional, tetapi direkomendasikan untuk MP3/M4A dan format lain yang
  memerlukan fallback.
- Inno Setup Compiler untuk membuat file installer `.exe`.

## Instalasi dari Sumber

Buka PowerShell atau Command Prompt pada folder proyek:

```powershell
cd "D:\Proyek-suka2\auidio analyze"
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

Pastikan folder `assets` dan `ui` tetap berada bersama `main.py`, karena aplikasi
membaca ikon dan komponen antarmuka dari kedua folder tersebut.

### FFmpeg

Pasang FFmpeg dan tambahkan lokasi `ffmpeg.exe` ke variabel lingkungan `PATH`.
Setelah itu buka kembali terminal atau aplikasi agar Windows memuat nilai
`PATH` yang baru.

## Membuat Build `.exe`

Gunakan `build_exe.bat` untuk membuat versi terdistribusi aplikasi dengan
PyInstaller.

```bat
build_exe.bat
```

Saat dijalankan, skrip ini akan:

1. Mengecek keberadaan `main.py`.
2. Membuat virtual environment khusus build bernama `build_venv` jika belum ada.
3. Mengaktifkan environment tersebut.
4. Memasang dependensi dari `requirements.txt` dan PyInstaller.
5. Menghapus hasil build lama pada folder `build` dan `dist\TrueAudioAnalyzer`.
6. Membuat aplikasi windowed `dist\TrueAudioAnalyzer\TrueAudioAnalyzer.exe`
   beserta seluruh file pendukungnya.
7. Menampilkan ukuran total hasil build.

`build_exe.bat` menggunakan mode `--onedir`, bukan `--onefile`, sehingga folder
`dist\TrueAudioAnalyzer` harus dipertahankan utuh saat aplikasi dijalankan.

## Membuat Installer `.exe`

Setelah proses PyInstaller berhasil, gunakan `installer_script.iss` pada
**Inno Setup Compiler**:

1. Instal Inno Setup Compiler dan buka `installer_script.iss`.
2. Pastikan `dist\TrueAudioAnalyzer` sudah berisi `TrueAudioAnalyzer.exe`.
3. Tekan `Ctrl+F9` atau pilih **Build > Compile**.
4. Inno Setup akan membaca seluruh isi folder `dist\TrueAudioAnalyzer`.
5. Installer selesai dibuat di folder `installer_output` dengan nama:
   `TrueAudioAnalyzer_Setup_v1.0.0.exe`.

Skrip `.iss` juga menentukan lokasi instalasi program, nama grup aplikasi,
ikon, pintasan desktop opsional, dan proses peluncuran aplikasi setelah
instalasi.

## Struktur Penting

```text
main.py                 Titik masuk aplikasi
core/                   Logika analisis dan pemrosesan audio
ui/                     Komponen tampilan dan berkas SVG
utils/                  Fungsi bantuan
assets/                 Ikon dan aset aplikasi
requirements.txt        Dependensi Python
build_exe.bat           Skrip build PyInstaller
installer_script.iss    Konfigurasi installer Inno Setup
```

## Folder yang Tidak Perlu Diupload

Folder dan file build, cache, environment, serta binary tidak disertakan pada
GitHub melalui `.gitignore`, antara lain:

- `.venv/` dan `build_venv/`
- `__pycache__/`, `.pytest_cache/`, dan cache Python lainnya
- `build/`, `dist/`, dan `installer_output/`
- File `*.exe`, `*.msi`, `*.spec`, dan file log

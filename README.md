# LocalOCR — OCR desktop 100% lokal (offline)

Mengubah gambar dan PDF (termasuk hasil scan) menjadi teks. Semua pemrosesan, model, riwayat, dan
file keluaran ada di komputer Anda. Tidak ada telemetri dan tidak ada panggilan jaringan saat bekerja.

> **Soal "akurasi 100%":** tidak ada engine OCR yang bisa menjamin 100% pada dokumen sembarang.
> Aplikasi ini mengejar akurasi setinggi mungkin (preprocessing, model `tessdata_best`, analisis layout)
> dan **membantu Anda mencapai 100% lewat verifikasi**: setiap kata punya skor confidence, kata yang
> meragukan di-highlight kuning, dan layar koreksi menyinkronkan gambar dengan teks. Angka akurasi yang
> terukur ada di bagian [Akurasi](#akurasi-yang-terukur) — baca batasannya.

## Fitur

| | |
|---|---|
| Input | drag & drop, pilih banyak file, folder (batch, rekursif); JPG/PNG/TIFF/BMP/PDF multi-halaman |
| **Bulk (banyak file)** | antrean dengan status per file, ETA, paralel opsional, lanjut meski ada file gagal, batal kapan saja, tambah file saat batch berjalan, ekspor massal, riwayat multi-pilih |
| Preprocessing | grayscale, hapus bayangan, kontras, denoise, binarisasi (none/otsu/sauvola/adaptive), deskew, koreksi perspektif, upscale otomatis; bisa dilihat hasilnya dan dimatikan |
| Layout | urutan baca benar untuk multi-kolom, paragraf, tabel bergaris |
| Confidence | per kata & baris; di bawah ambang (default 90%) di-highlight kuning |
| Verifikasi | gambar asli di kiri, teks bisa diedit di kanan, klik kata ⇄ kursor tersinkron |
| Saran ejaan | offline (SymSpell, Indonesia + Inggris); **hanya saran**, tidak diterapkan otomatis |
| Ekspor | TXT, DOCX (tabel jadi tabel Word), JSON (bbox + confidence), PDF searchable |
| Riwayat | SQLite lokal, pencarian teks penuh (FTS5), buka ulang, hapus |
| Enkripsi | opsional, password (Fernet + scrypt) |
| Engine | Tesseract 5 (LSTM) — teruji; PaddleOCR — adapter tersedia, **belum diuji** |

## Instalasi

Butuh Python ≥ 3.11 dan program **Tesseract 5**.

```bash
# Linux (Debian/Ubuntu)
sudo apt install tesseract-ocr
sudo apt install libegl1 libgl1 libxkbcommon0 libdbus-1-3 libfontconfig1   # library Qt untuk GUI
# macOS:   brew install tesseract
# Windows: pasang installer Tesseract 5 (UB Mannheim), pastikan folder-nya ada di PATH
```

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m localocr setup-models    # SEKALI SAJA, butuh internet (lihat di bawah)
```

`setup-models` mengunduh model **tessdata_best** (`eng`, `ind`; ±24 MB) dan daftar kata Indonesia ke
`./models`. Setelah itu aplikasi tidak butuh internet. Tanpa internet: `setup-models --no-download` menyalin
model dari instalasi Tesseract sistem (biasanya versi "fast", sedikit kurang akurat) — atau salin file
`.traineddata` sendiri ke `models/tessdata/`.

> Instalasi di Windows dan macOS **belum diuji** (pengembangan dan tes dilakukan di Linux).

## Pemakaian

```bash
python -m localocr gui                                   # aplikasi desktop
python -m localocr run scan.pdf foto.jpg folder/ --lang ind+eng --format txt,docx,json,pdf --out hasil/
python -m localocr run folder_besar/ --format txt,pdf --workers 4 --skip-existing   # bulk: 4 file paralel, lanjutkan yang terputus
python -m localocr run dok.png --save-history --password rahasia   # simpan ke riwayat terenkripsi
python -m localocr history "kata kunci" --password rahasia
python -m localocr eval tests/samples                    # hitung CER/WER
```

Di GUI: seret file/folder ke jendela → OCR berjalan di latar → periksa kata kuning → koreksi di panel
kanan → **Ctrl+S** menyimpan → **Ekspor**. Menu *Laporan akurasi* membandingkan OCR murni dengan koreksi
Anda (akurasi sebenarnya) atau dengan file `.txt` acuan.

Pengaturan (`config.json`, atau dialog Pengaturan): engine, bahasa (`ind+eng`), ambang confidence, GPU
(PaddleOCR), DPI PDF, folder data, dan semua opsi preprocessing.

## Memproses banyak file (bulk)

**GUI** — seret banyak file/folder ke jendela (atau *Buka file…* dengan multi-pilih, *Buka folder*). Panel
**Antrean batch** (tab di samping Riwayat) menampilkan tiap file: ⏳ menunggu → ⚙ memproses → ✔ selesai / ✖ gagal
(arahkan kursor ke ✖ untuk alasannya), jumlah halaman, confidence, dan perkiraan sisa waktu. Klik dua kali
baris untuk membukanya. File yang gagal (rusak, PDF berpassword, dll.) **tidak menghentikan** yang lain, dan
dirangkum di akhir. *Batalkan OCR* menghentikan sisa antrean. File yang diseret saat batch masih berjalan
masuk ke batch berikutnya, tidak ditolak.

- **Ekspor massal** (Ctrl+Shift+E, atau tombol di panel antrean): mengekspor semua dokumen terpilih di
  Riwayat (Cmd/Shift+klik), atau seluruh antrean selesai bila tidak ada yang dipilih. Format dan folder dipilih
  sekali; nama keluaran unik (`scan`, `scan_2`, …); koreksi manual ikut terekspor; satu dokumen bermasalah
  tidak menggagalkan yang lain.
- **Paralel**: *Pengaturan → File paralel (batch)*, atau `--workers N` di CLI. Hasilnya identik dengan mode
  berurutan (diuji). Pada batch kecil di mesin uji 4-core: 1 pekerja ±8,8 dtk, 2 pekerja ±6,8 dtk, 4 pekerja
  ±4,8 dtk (5 file) — percepatan nyata tetapi bukan linear, karena Tesseract sendiri sudah memakai beberapa
  thread; lebih banyak pekerja juga berarti lebih banyak RAM.
- **CLI**: `--skip-existing` melewati file yang keluarannya sudah ada (melanjutkan batch yang terputus);
  nama keluaran dijamin unik walau ada file bernama sama di folder berbeda; ringkasan akhir
  (`N berhasil, M gagal`) dan exit code 1 bila ada yang gagal.

## Struktur

```
localocr/
  core/           models.py (struktur data), source.py (gambar/PDF), engine.py (Tesseract/Paddle),
                  layout.py (kolom, paragraf, tabel), pipeline.py, batch.py (bulk), edit.py
  preprocessing/  steps.py
  postprocess/    spell.py (saran ejaan)
  export/         txt, docx, json, pdf searchable
  storage/        db.py (SQLite + FTS5 + enkripsi)
  gui/            app.py, main_window.py, widgets.py
  evaluate.py     CER/WER        setup_models.py  (SATU-SATUNYA modul berjaringan, manual)
tests/            tes otomatis; make_samples.py membuat sampel + teks acuan
```

Koordinat kata selalu dalam piksel **gambar asli**; transformasi preprocessing (perspektif, upscale,
deskew) dicatat sebagai satu matriks sehingga kotak kata tetap pas di gambar asli.

## Akurasi yang terukur

Semua angka di bawah dari **sampel sintetis** (teks dirender dengan font bersih, lalu diberi rotasi, noise,
bayangan, perspektif). Sampel ini **jauh lebih mudah daripada dokumen nyata** — jangan dibaca sebagai akurasi
Anda. Ukur pada dokumen Anda sendiri: koreksi hasilnya lalu buka *Laporan akurasi*.

`python -m localocr eval tests/samples` (9 berkas, 828 kata acuan, engine Tesseract + tessdata_best):

| berkas | CER | WER |
|---|---|---|
| clean_id, clean_en, two_col, lowres, photo, noisy_shadow, scan.pdf, textlayer.pdf | 0,00% | 0,00% |
| skewed_noisy.png | 0,51% | 2,00% |
| **total berbobot** | **0,04%** | **0,12%** |

**Uji ketahanan** — 12 scan acak (rotasi ±5°, noise σ 8–24, bayangan, 3 font) × mode binarisasi:

| binarisasi | CER total | varian sempurna |
|---|---|---|
| `none` (default) | 0,078% | 10/12 |
| otsu | 0,117% | 9/12 |
| sauvola | 0,137% | 8/12 |
| adaptive | 0,215% | 8/12 |

Dari 1.257 kata (7 sampel tetap + 12 varian acak di atas), hanya 3 yang salah — ketiganya simbol `%` terbaca `26` (font serif + noise). Pada ambang
confidence 90%, **2 dari 3 ter-flag** (hanya 1,1% kata perlu dilihat); pada 96% ketiganya ter-flag tetapi
36,8% kata harus diperiksa. Jadi: confidence membantu tetapi **tidak menjamin** semua salah baca tertangkap,
terutama angka/simbol. Untuk dokumen penting, baca ulang bagian angka.

### Hal yang pernah salah dan sudah diperbaiki (dan dijaga tes)
- Deteksi perspektif salah-positif pada scan ber-noise/berbayang merusak halaman (CER 36%) → kini wajib
  ada kontras kertas–latar dan sudut di dalam bingkai (`test_noisy_shaded_scan_is_not_mistaken_for_photo`).
- Dua kolom dengan jarak antarkolom sempit digabung Tesseract (CER 69%) → pemisahan kolom sendiri.
- Saran ejaan tidak deterministik (urutan `set`) → diurutkan; tes lolos di 12 hash-seed berbeda.
- Flag "dirty" editor basi menimpa dokumen berikutnya setelah dokumen aktif dihapus.

## Batasan yang perlu Anda tahu

- **Tulisan tangan tidak didukung** (Tesseract untuk teks cetak). Dokumen resolusi sangat rendah, kabur,
  atau berlatar ramai akan jauh kurang akurat.
- Tabel: hanya tabel **bergaris**; sel gabungan hanya didekati. Tabel tanpa garis dibaca sebagai teks biasa.
- Judul yang melintasi beberapa kolom bisa terpotong saat pemisahan kolom aktif.
- Perspektif hanya dikoreksi untuk foto dengan kontras kertas–latar jelas dan sudut kertas terlihat penuh.
- **PaddleOCR**: adapter ada tetapi belum pernah dijalankan (paket tidak terpasang saat pengembangan);
  perlu menaruh model di `models/paddle/<bahasa>/{det,rec,cls}` agar offline.
- **GUI**: diuji otomatis (mode offscreen, termasuk klik mouse tersimulasi) dan lewat tangkapan layar,
  bukan dipakai interaktif di desktop sungguhan.
- Enkripsi menutupi nama dokumen, teks, hasil OCR, dan file sumber. Waktu, jumlah halaman, rata-rata
  confidence, engine, dan bahasa tetap terbaca. Pada database terenkripsi pencarian dilakukan di memori
  (tanpa indeks FTS) sehingga lebih lambat untuk riwayat besar. **Lupa password = data tidak bisa dipulihkan.**
- File sumber disimpan utuh di dalam database (agar dokumen bisa dibuka ulang dengan gambarnya), sehingga
  database membesar mengikuti ukuran file yang diproses.

## Jaminan offline

- Tidak ada modul runtime yang meng-impor pustaka jaringan (`socket`, `urllib`, `requests`, Qt Network /
  WebEngine, dll.) — diperiksa dengan analisis AST di `tests/test_offline.py`.
- Satu-satunya kode berjaringan adalah `setup_models.py`, dijalankan manual.
- Tes menjalankan alur lengkap (OCR → DB terenkripsi → ekspor 4 format → saran ejaan) dengan semua
  koneksi soket **diblokir**.

## Tes

```bash
python tests/make_samples.py      # (opsional) buat ulang sampel
python -m pytest tests -q         # ±3 menit
# tes GUI dirancang dilewati otomatis bila PySide6/library Qt sistem tidak bisa diimpor
# (mekanisme itu belum diuji pada mesin tanpa library tersebut)
```

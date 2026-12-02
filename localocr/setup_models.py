"""Siapkan model ke ./models. SATU-SATUNYA modul yang boleh memakai jaringan, dan hanya saat dijalankan
manual (`python -m localocr setup-models`). Setelah selesai, aplikasi berjalan sepenuhnya offline."""
from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

from .config import Config

TESS_URL = "https://raw.githubusercontent.com/tesseract-ocr/{repo}/main/{lang}.traineddata"
ID_DICT_URL = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/id/id_50k.txt"
SYSTEM_TESSDATA = [
    "/usr/share/tesseract-ocr/5/tessdata", "/usr/share/tesseract-ocr/4.00/tessdata", "/usr/share/tessdata",
    "/usr/local/share/tessdata", "/opt/homebrew/share/tessdata", "/usr/local/Cellar/tesseract/*/share/tessdata",
    r"C:\Program Files\Tesseract-OCR\tessdata", r"C:\Program Files (x86)\Tesseract-OCR\tessdata",
]
MIN_BYTES = 500_000


def _download(url: str, dest: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "localocr-setup"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
    except Exception as e:  # jaringan: apa pun alasannya, lanjut ke cadangan
        print(f"  gagal mengunduh {url}: {e}")
        return False
    if len(data) < 1000:
        print(f"  respons tidak valid dari {url}")
        return False
    dest.write_bytes(data)
    return True


def setup_models(cfg: Config, langs: list[str], best: bool = True, allow_download: bool = True) -> int:
    tdir, ddir = cfg.tessdata_path, cfg.dict_path
    tdir.mkdir(parents=True, exist_ok=True)
    ddir.mkdir(parents=True, exist_ok=True)
    repo = "tessdata_best" if best else "tessdata_fast"
    rc = 0
    for lang in [l.strip() for l in langs if l.strip()]:
        dest = tdir / f"{lang}.traineddata"
        if dest.exists() and dest.stat().st_size > (MIN_BYTES if lang != "osd" else 0):
            print(f"[ada]    {dest}")
            continue
        ok = allow_download and _download(TESS_URL.format(repo=repo, lang=lang), dest)
        if ok and dest.stat().st_size < 100_000:
            dest.unlink()
            ok = False
        if not ok:
            import glob
            for pattern in SYSTEM_TESSDATA:
                for d in glob.glob(pattern):
                    src = Path(d) / f"{lang}.traineddata"
                    if src.exists():
                        shutil.copy2(src, dest)
                        print(f"[salin]  {src} -> {dest} (model bawaan sistem; mungkin versi 'fast')")
                        ok = True
                        break
                if ok:
                    break
        if ok:
            print(f"[siap]   {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"[GAGAL]  model '{lang}' tidak ditemukan. Unduh manual dari "
                  f"https://github.com/tesseract-ocr/{repo} ke {tdir}")
            rc = 1
    idd = ddir / "id_50k.txt"
    if not idd.exists() and allow_download:
        print("[kamus]  mengunduh daftar frekuensi kata Indonesia ...")
        if not _download(ID_DICT_URL, idd):
            print("         (opsional) koreksi ejaan Indonesia akan nonaktif tanpa file ini.")
    elif idd.exists():
        print(f"[ada]    {idd}")
    return rc


if __name__ == "__main__":
    sys.exit(setup_models(Config.load(), ["eng", "ind"]))

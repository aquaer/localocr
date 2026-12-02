"""Pembaca sumber dokumen (gambar & PDF) dari bytes, sehingga file asli bisa disimpan di database."""
from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ..errors import CorruptFileError, OutOfMemoryOCRError

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
PDF_EXTS = {".pdf"}
SUPPORTED_EXTS = IMAGE_EXTS | PDF_EXTS

# PyMuPDF/MuPDF tidak dijamin thread-safe; semua akses PDF diserialkan (OCR-nya tetap paralel)
PDF_LOCK = threading.RLock()

Image.MAX_IMAGE_PIXELS = None  # batas kita sendiri (max_megapixels) menggantikan peringatan bom dekompresi


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTS


class DocumentSource:
    """Satu file masukan. ``render`` menghasilkan gambar BGR uint8 per halaman."""

    def __init__(self, data: bytes, name: str, max_megapixels: float = 150.0):
        self.data = data
        self.name = name
        self.ext = Path(name).suffix.lower()
        self.max_megapixels = max_megapixels
        self._pdf = None
        self._img: Optional[Image.Image] = None
        if self.ext in PDF_EXTS:
            self.kind = "pdf"
            self._open_pdf()
        elif self.ext in IMAGE_EXTS:
            self.kind = "image"
            self._open_image()
        else:
            raise CorruptFileError(f"Format file tidak didukung: '{self.ext or name}'. "
                                   f"Didukung: {', '.join(sorted(SUPPORTED_EXTS))}")

    # -- pembuatan -------------------------------------------------------------
    @classmethod
    def from_path(cls, path: str | Path, max_megapixels: float = 150.0) -> "DocumentSource":
        p = Path(path)
        try:
            data = p.read_bytes()
        except OSError as e:
            raise CorruptFileError(f"File tidak bisa dibaca: {p} ({e})") from e
        if not data:
            raise CorruptFileError(f"File kosong: {p.name}")
        return cls(data, p.name, max_megapixels)

    def _open_pdf(self) -> None:
        import pymupdf as fitz  # PyMuPDF
        with PDF_LOCK:
            try:
                self._pdf = fitz.open(stream=self.data, filetype="pdf")
            except Exception as e:  # fitz melempar berbagai tipe error
                raise CorruptFileError(f"PDF rusak atau tidak bisa dibuka: {self.name} ({e})") from e
            if self._pdf.needs_pass:
                raise CorruptFileError(f"PDF dilindungi password: {self.name}")
            if self._pdf.page_count == 0:
                raise CorruptFileError(f"PDF tidak berisi halaman: {self.name}")

    def _open_image(self) -> None:
        try:
            self._img = Image.open(io.BytesIO(self.data))
            self._img.load() if getattr(self._img, "n_frames", 1) == 1 else self._img.seek(0)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
            raise CorruptFileError(f"Gambar rusak atau formatnya tidak dikenali: {self.name} ({e})") from e

    # -- info -------------------------------------------------------------------
    @property
    def page_count(self) -> int:
        if self.kind == "pdf":
            return self._pdf.page_count
        return getattr(self._img, "n_frames", 1)

    # -- render -----------------------------------------------------------------
    def render(self, index: int, dpi: int = 300) -> tuple[np.ndarray, Optional[float]]:
        """Kembalikan (gambar BGR, perkiraan DPI dari metadata atau None)."""
        if not 0 <= index < self.page_count:
            raise IndexError(index)
        if self.kind == "pdf":
            return self._render_pdf(index, dpi), float(dpi)
        return self._render_image(index)

    def _guard(self, w: int, h: int) -> None:
        if w * h > self.max_megapixels * 1e6:
            raise OutOfMemoryOCRError(
                f"Gambar terlalu besar ({w}x{h} = {w * h / 1e6:.0f} MP; batas {self.max_megapixels:.0f} MP). "
                "Perkecil resolusi atau naikkan 'max_megapixels' di pengaturan.")

    def _render_pdf(self, index: int, dpi: int) -> np.ndarray:
        import pymupdf as fitz
        page = self._pdf[index]
        z = dpi / 72.0
        self._guard(int(page.rect.width * z), int(page.rect.height * z))
        try:
            with PDF_LOCK:
                pix = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
        except MemoryError as e:
            raise OutOfMemoryOCRError("Memori tidak cukup untuk merender halaman PDF; turunkan DPI PDF.") from e
        except Exception as e:
            raise CorruptFileError(f"Halaman {index + 1} PDF tidak bisa dirender: {e}") from e
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if pix.n == 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    def _render_image(self, index: int) -> tuple[np.ndarray, Optional[float]]:
        img = self._img
        try:
            if getattr(img, "n_frames", 1) > 1:
                img.seek(index)
            self._guard(*img.size)
            dpi = img.info.get("dpi")
            dpi_val = float(dpi[0]) if dpi and dpi[0] and dpi[0] > 1 else None
            im = ImageOps.exif_transpose(img)
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, rgba)
            rgb = np.asarray(im.convert("RGB"))
        except MemoryError as e:
            raise OutOfMemoryOCRError("Memori tidak cukup untuk memuat gambar.") from e
        except (OSError, ValueError, EOFError) as e:
            raise CorruptFileError(f"Gambar rusak: {self.name} ({e})") from e
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), dpi_val

    # -- lapisan teks PDF -------------------------------------------------------------
    def text_layer_words(self, index: int, dpi: int = 300, min_chars: int = 20):
        """Daftar (teks, bbox, block, line) dari teks asli PDF dalam piksel pada ``dpi``; None bila tak ada."""
        if self.kind != "pdf":
            return None
        with PDF_LOCK:
            page = self._pdf[index]
            words = page.get_text("words", sort=True)
        if sum(len(w[4]) for w in words) < min_chars:
            return None
        z = dpi / 72.0
        out = []
        for x0, y0, x1, y1, txt, blk, ln, _ in words:
            if txt.strip():
                out.append((txt, (int(x0 * z), int(y0 * z), int(x1 * z + 0.999), int(y1 * z + 0.999)), blk, ln))
        return out

    def close(self) -> None:
        if self._pdf is not None:
            with PDF_LOCK:
                self._pdf.close()

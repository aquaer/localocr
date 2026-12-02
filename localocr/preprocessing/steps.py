"""Preprocessing gambar untuk menaikkan akurasi OCR.

Semua transformasi geometri (perspektif, upscale, deskew) dicatat dalam satu matriks
homografi 3x3 ``matrix`` (asli -> terproses) sehingga kotak kata dari engine bisa
dipetakan balik ke koordinat gambar asli (``PreprocessResult.to_original``).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..config import PreprocessConfig
from ..core.models import BBox

log = logging.getLogger("localocr.preprocess")

MIN_PAGE_BACKGROUND_CONTRAST = 60.0  # beda rata-rata abu-abu kertas vs latar (foto asli ~160, salah-positif ~30)
TARGET_GLYPH_PX = 28.0  # tinggi huruf (persentil 75) yang ideal untuk Tesseract ~ 300 DPI


@dataclass
class PreprocessResult:
    image: np.ndarray                    # gambar yang diberikan ke engine OCR (uint8)
    matrix: np.ndarray                   # 3x3: koordinat asli -> terproses
    original_size: tuple[int, int]       # (w, h)
    info: dict = field(default_factory=dict)

    def to_original(self, box: BBox) -> BBox:
        """Petakan kotak (koordinat terproses) kembali ke koordinat gambar asli."""
        inv = np.linalg.inv(self.matrix)
        x0, y0, x1, y1 = box
        pts = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pts, inv)[0]
        w, h = self.original_size
        nx0 = int(np.clip(np.floor(mapped[:, 0].min()), 0, w))
        ny0 = int(np.clip(np.floor(mapped[:, 1].min()), 0, h))
        nx1 = int(np.clip(np.ceil(mapped[:, 0].max()), 0, w))
        ny1 = int(np.clip(np.ceil(mapped[:, 1].max()), 0, h))
        return (nx0, ny0, nx1, ny1)


# ---------------------------------------------------------------------------
# utilitas
# ---------------------------------------------------------------------------
def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _odd(n: float) -> int:
    n = int(max(3, round(n)))
    return n if n % 2 else n + 1


def _otsu_ink(gray: np.ndarray) -> np.ndarray:
    """Masker biner tinta (teks=255) dari Otsu terbalik."""
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return b


def glyph_height_p75(gray: np.ndarray) -> Optional[float]:
    """Perkiraan tinggi huruf (persentil 75 tinggi komponen terhubung). None bila tak ada teks."""
    scale = 1.0
    work = gray
    if max(gray.shape) > 3000:  # percepat pada gambar raksasa
        scale = 3000.0 / max(gray.shape)
        work = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = _otsu_ink(work)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n < 6:
        return None
    h = stats[1:, cv2.CC_STAT_HEIGHT]
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = (area >= 6) & (h >= 3) & (h < work.shape[0] * 0.2)
    if keep.sum() < 5:
        return None
    return float(np.percentile(h[keep], 75)) / scale


# ---------------------------------------------------------------------------
# geometri
# ---------------------------------------------------------------------------
def find_document_quad(gray: np.ndarray) -> Optional[np.ndarray]:
    """Cari sudut halaman (foto dokumen). None bila gambar sudah berupa halaman penuh."""
    h, w = gray.shape
    scale = 800.0 / max(h, w)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    s = 1.0 if scale >= 1 else scale
    blur = cv2.GaussianBlur(small, (9, 9), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    img_area = small.shape[0] * small.shape[1]
    area = cv2.contourArea(c)
    if area < 0.25 * img_area or area > 0.97 * img_area:
        return None
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return None
    pts = approx.reshape(4, 2).astype(np.float32) / s
    # urutkan: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah
    sm, df = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    quad = np.array([pts[np.argmin(sm)], pts[np.argmin(df)], pts[np.argmax(sm)], pts[np.argmax(df)]],
                    dtype=np.float32)
    # sudah hampir sejajar sumbu -> tak perlu perspektif
    box = np.array([[quad[:, 0].min(), quad[:, 1].min()], [quad[:, 0].max(), quad[:, 1].min()],
                    [quad[:, 0].max(), quad[:, 1].max()], [quad[:, 0].min(), quad[:, 1].max()]])
    if np.abs(quad - box).max() < 0.012 * max(h, w):
        return None
    return quad if _looks_like_page_on_background(gray, quad) else None


def _looks_like_page_on_background(gray: np.ndarray, quad: np.ndarray) -> bool:
    """Pengaman anti salah-positif. Scan ber-noise/berbayang sering menghasilkan 'kuadrilateral' yang
    sebenarnya hanya separuh gambar yang lebih terang (mengirim CER dari ~0% ke ~36% saat di-warp).
    Foto dokumen sungguhan punya (1) kontras jelas antara kertas dan latar, dan (2) sudut-sudut
    kertas berada DI DALAM bingkai foto."""
    h, w = gray.shape
    margin = 0.005 * max(h, w)
    on_border = sum(1 for x, y in quad if x < margin or y < margin or x > w - 1 - margin or y > h - 1 - margin)
    if on_border > 1:
        return False
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    outside = gray[mask == 0]
    if outside.size < 0.03 * h * w:
        return False
    return float(gray[mask > 0].mean()) - float(outside.mean()) >= MIN_PAGE_BACKGROUND_CONTRAST


def perspective_matrix(quad: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    tl, tr, br, bl = quad
    width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(quad, dst), (width, height)


def estimate_skew(gray: np.ndarray, limit: float = 15.0) -> float:
    """Sudut koreksi (derajat; positif = putar berlawanan jarum jam) via profil proyeksi."""
    scale = 1000.0 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    ink = _otsu_ink(small).astype(np.float32) / 255.0
    if ink.sum() < 50:
        return 0.0
    h, w = ink.shape
    centre = (w / 2.0, h / 2.0)

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(centre, angle, 1.0)
        rot = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        prof = rot.sum(axis=1)
        return float(np.sum(np.diff(prof) ** 2))

    coarse = np.arange(-limit, limit + 0.01, 0.5)
    best = max(coarse, key=score)
    fine = np.arange(best - 0.5, best + 0.51, 0.1)
    best = max(fine, key=score)
    # tanpa struktur baris (mis. gambar foto) -> jangan putar
    if score(best) < 1.02 * score(0.0):
        return 0.0
    return float(best)


def rotation_matrix_expanded(size: tuple[int, int], angle: float) -> tuple[np.ndarray, tuple[int, int]]:
    """Matriks affine 3x3 untuk rotasi `angle` derajat dengan kanvas diperluas."""
    w, h = size
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    m[0, 2] += nw / 2.0 - w / 2.0
    m[1, 2] += nh / 2.0 - h / 2.0
    m3 = np.vstack([m, [0, 0, 1]])
    return m3, (nw, nh)


# ---------------------------------------------------------------------------
# fotometri
# ---------------------------------------------------------------------------
def remove_shadow(gray: np.ndarray) -> np.ndarray:
    """Normalisasi latar: bagi dengan estimasi latar (hapus bayangan/gradien cahaya)."""
    h, w = gray.shape
    f = min(1.0, 600.0 / max(h, w))
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
    k = _odd(max(9, max(small.shape) / 40))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (_odd(k * 1.5), _odd(k * 1.5)), 0)
    if f < 1:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = np.maximum(bg, 1)
    return cv2.divide(gray, bg, scale=255)


def stretch_contrast(gray: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(gray, (1, 99))
    if hi - lo < 20:
        return gray
    out = (gray.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


def noise_sigma(gray: np.ndarray) -> float:
    """Estimasi sigma noise (Immerkaer)."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6.0 * (w - 2) * (h - 2)))


def denoise(gray: np.ndarray) -> tuple[np.ndarray, float]:
    sigma = noise_sigma(gray)
    if sigma < 2.5:
        return gray, sigma
    h = float(min(18.0, 3.0 + sigma))
    return cv2.fastNlMeansDenoising(gray, None, h, 7, 21), sigma


def sauvola(gray: np.ndarray, window: int, k: float = 0.2, r: float = 128.0) -> np.ndarray:
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (window, window), borderType=cv2.BORDER_REPLICATE)
    sq = cv2.boxFilter(g * g, -1, (window, window), borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    thr = mean * (1 + k * (std / r - 1))
    return np.where(g > thr, 255, 0).astype(np.uint8)


def binarize(gray: np.ndarray, method: str) -> np.ndarray:
    if method == "otsu":
        _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return b
    if method == "sauvola":
        return sauvola(gray, _odd(max(25, max(gray.shape) / 60)))
    if method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                     _odd(max(25, max(gray.shape) / 80)), 15)
    return gray


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------
def preprocess(img: np.ndarray, cfg: PreprocessConfig, dpi_hint: Optional[float] = None) -> PreprocessResult:
    """Jalankan preprocessing sesuai ``cfg``. Input BGR/gray/BGRA uint8."""
    h0, w0 = img.shape[:2]
    info: dict = {"steps": []}
    matrix = np.eye(3)
    gray = to_gray(img)

    if not cfg.enabled:
        info["steps"].append("disabled")
        out = gray if gray.ndim == 2 else to_gray(gray)
        return PreprocessResult(out, matrix, (w0, h0), info)

    # 1. perspektif ---------------------------------------------------------
    if cfg.perspective:
        quad = find_document_quad(gray)
        if quad is not None:
            m, (pw, ph) = perspective_matrix(quad)
            gray = cv2.warpPerspective(gray, m, (pw, ph), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            matrix = m @ matrix
            info["steps"].append("perspective")

    # 2. upscale (berdasar tinggi huruf = DPI efektif) ------------------------
    if cfg.upscale:
        g75 = glyph_height_p75(gray)
        if g75:
            eff_dpi = cfg.target_dpi * g75 / TARGET_GLYPH_PX
            scale = TARGET_GLYPH_PX / g75
            info["glyph_height_px"] = round(g75, 1)
        elif dpi_hint:
            eff_dpi, scale = dpi_hint, cfg.target_dpi / dpi_hint
        else:
            eff_dpi, scale = None, 1.0
        if eff_dpi:
            info["effective_dpi"] = round(eff_dpi)
        scale = min(scale, cfg.max_upscale)
        if scale > 1.15:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            matrix = np.diag([scale, scale, 1.0]) @ matrix
            info["steps"].append(f"upscale x{scale:.2f}")

    # 3. deskew -----------------------------------------------------------------
    if cfg.deskew:
        angle = estimate_skew(gray)
        info["skew_angle"] = round(angle, 2)
        if abs(angle) >= 0.2:
            rm, (nw, nh) = rotation_matrix_expanded((gray.shape[1], gray.shape[0]), angle)
            bg = int(np.median(np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])))
            gray = cv2.warpAffine(gray, rm[:2], (nw, nh), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
            matrix = rm @ matrix
            info["steps"].append(f"deskew {angle:+.2f}deg")

    # 4. fotometri ---------------------------------------------------------------
    if cfg.remove_shadow:
        gray = remove_shadow(gray)
        info["steps"].append("shadow-removal")
    if cfg.contrast:
        gray = stretch_contrast(gray)
        info["steps"].append("contrast")
    if cfg.denoise:
        gray, sigma = denoise(gray)
        info["noise_sigma"] = round(sigma, 2)
        if sigma >= 2.5:
            info["steps"].append("denoise")
    if cfg.binarize and cfg.binarize != "none":
        gray = binarize(gray, cfg.binarize)
        info["steps"].append(f"binarize:{cfg.binarize}")

    return PreprocessResult(gray, matrix, (w0, h0), info)

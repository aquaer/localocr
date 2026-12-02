"""Analisis layout: pengelompokan baris/paragraf (untuk engine tanpa layout) dan deteksi tabel bergaris."""
from __future__ import annotations

import cv2
import numpy as np

from .engine import RawWord
from .models import BBox, Cell, Table


# ---------------------------------------------------------------------------
# kolom, baris, paragraf (berbasis posisi kata; independen dari engine)
# ---------------------------------------------------------------------------
def relayout_words(words: list[RawWord], force: bool = False) -> list[RawWord]:
    """Susun ulang block/par/line dari posisi kata.

    - Bila ``force`` False (engine punya analisis layout sendiri, mis. Tesseract), susun ulang
      HANYA saat terdeteksi >= 2 kolom (Tesseract sering menggabungkan baris lintas kolom bila
      jarak antarkolom sempit). Dokumen satu kolom dibiarkan apa adanya.
    - Bila ``force`` True (engine hanya memberi kata + kotak), selalu susun ulang.
    """
    if not words:
        return words
    cols = _xy_cut_columns(words)
    if len(cols) < 2 and not force:
        return words
    out: list[RawWord] = []
    for block_id, col in enumerate(cols):
        lines = _cluster_lines(col)
        heights = sorted(max(w.bbox[3] for w in ln) - min(w.bbox[1] for w in ln) for ln in lines)
        med_h = heights[len(heights) // 2]
        par, prev_bottom = 0, None
        for li, ln in enumerate(lines):
            top = min(w.bbox[1] for w in ln)
            if prev_bottom is not None and top - prev_bottom > 0.6 * med_h:
                par += 1
            prev_bottom = max(w.bbox[3] for w in ln)
            for w in sorted(ln, key=lambda w: w.bbox[0]):
                out.append(RawWord(w.text, w.conf, w.bbox, block_id, par, li))
    return out


def _cluster_lines(words: list[RawWord]) -> list[list[RawWord]]:
    """Kelompokkan kata menjadi baris berdasarkan tumpang-tindih vertikal."""
    ordered = sorted(words, key=lambda w: (w.bbox[1] + w.bbox[3]) / 2)
    lines: list[list[RawWord]] = []
    spans: list[list[int]] = []  # [y0, y1] tiap baris
    for w in ordered:
        y0, y1 = w.bbox[1], w.bbox[3]
        h = max(1, y1 - y0)
        placed = False
        if spans:
            s0, s1 = spans[-1]
            overlap = min(y1, s1) - max(y0, s0)
            if overlap >= 0.5 * min(h, s1 - s0):
                lines[-1].append(w)
                spans[-1] = [min(s0, y0), max(s1, y1)]
                placed = True
        if not placed:
            lines.append([w])
            spans.append([y0, y1])
    return lines


def _xy_cut_columns(words: list[RawWord], depth: int = 0) -> list[list[RawWord]]:
    """Pemotongan vertikal rekursif: pisahkan di celah kosong lebar yang melintasi hampir seluruh teks."""
    if len(words) < 12 or depth > 2:
        return [words]
    x_min = min(w.bbox[0] for w in words)
    x_max = max(w.bbox[2] for w in words)
    span = x_max - x_min
    if span < 200:
        return [words]
    heights = sorted(w.bbox[3] - w.bbox[1] for w in words)
    med_h = heights[len(heights) // 2]
    occ = np.zeros(span + 1, dtype=np.float64)           # bobot tinggi kata per posisi x
    for w in words:
        occ[w.bbox[0] - x_min:w.bbox[2] - x_min + 1] += (w.bbox[3] - w.bbox[1])
    thresh = 0.04 * occ.max()
    lo, hi = int(span * 0.2), int(span * 0.8)
    best, run_start = None, None
    for x in range(lo, hi + 1):
        empty = x < hi and occ[x] <= thresh
        if empty and run_start is None:
            run_start = x
        elif not empty and run_start is not None:
            width = x - run_start
            if width >= 1.5 * med_h and (best is None or width > best[1]):
                best = (run_start, width)
            run_start = None
    if best is None:
        return [words]
    cut = x_min + best[0] + best[1] // 2
    left = [w for w in words if (w.bbox[0] + w.bbox[2]) / 2 < cut]
    right = [w for w in words if (w.bbox[0] + w.bbox[2]) / 2 >= cut]
    if len(left) < 6 or len(right) < 6:
        return [words]
    return _xy_cut_columns(left, depth + 1) + _xy_cut_columns(right, depth + 1)


# ---------------------------------------------------------------------------
# tabel bergaris
# ---------------------------------------------------------------------------
def detect_tables(gray: np.ndarray, min_size: int = 80) -> list[Table]:
    """Deteksi tabel yang memiliki garis grid. Mengembalikan Table tanpa teks (diisi kemudian)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 25), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 25)))
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk)
    vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)
    grid = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tables: list[Table] = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < min_size or bh < min_size or bw * bh > 0.95 * w * h:
            continue
        sub = grid[y:y + bh, x:x + bw]
        inv = cv2.bitwise_not(sub)
        n, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        rects = []
        for i in range(1, n):
            cx, cy, cw, ch, area = stats[i]
            touches = cx <= 1 or cy <= 1 or cx + cw >= bw - 1 or cy + ch >= bh - 1
            if touches or cw < 12 or ch < 10 or area < 0.5 * cw * ch:
                continue
            rects.append((x + cx, y + cy, x + cx + cw, y + cy + ch))
        if len(rects) < 4:
            continue
        tables.append(_arrange_cells((x, y, x + bw, y + bh), rects))
    tables = [t for t in tables if t.n_rows >= 2 and t.n_cols >= 2]
    tables.sort(key=lambda t: (t.bbox[1], t.bbox[0]))
    return tables


def _cluster(values: list[float], tol: float) -> list[int]:
    """Beri indeks klaster pada nilai terurut (nilai berdekatan <= tol sekelompok)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ids = [0] * len(values)
    cur, last = 0, None
    for i in order:
        if last is not None and values[i] - last > tol:
            cur += 1
        ids[i] = cur
        last = values[i]
    return ids


def _arrange_cells(bbox: BBox, rects: list[BBox]) -> Table:
    # Pada grid bergaris, sel sekolom/sebaris punya tepi hampir identik -> toleransi kecil
    # (dibatasi oleh sel terkecil agar kolom sempit tidak menyatu dengan tetangganya).
    small_h = float(np.percentile([r[3] - r[1] for r in rects], 10))
    small_w = float(np.percentile([r[2] - r[0] for r in rects], 10))
    rows = _cluster([r[1] for r in rects], max(6.0, 0.25 * small_h))
    cols = _cluster([r[0] for r in rects], max(6.0, 0.25 * small_w))
    cells = [Cell(rows[i], cols[i], r) for i, r in enumerate(rects)]
    return Table(bbox, max(rows) + 1, max(cols) + 1, sorted(cells, key=lambda c: (c.row, c.col)))


def fill_tables(tables: list[Table], words: list[RawWord]) -> None:
    """Isi teks sel dari kata (koordinat harus sama dengan tabel)."""
    for t in tables:
        for cell in t.cells:
            x0, y0, x1, y1 = cell.bbox
            inside = [w for w in words
                      if x0 <= (w.bbox[0] + w.bbox[2]) / 2 <= x1 and y0 <= (w.bbox[1] + w.bbox[3]) / 2 <= y1
                      and w.text.strip("|_-—–=~ ")]  # buang sisa garis tabel yang terbaca sebagai karakter
            inside.sort(key=lambda w: (round((w.bbox[1] + w.bbox[3]) / 2 / 10), w.bbox[0]))
            cell.text = " ".join(w.text for w in inside)
            cell.conf = sum(w.conf for w in inside) / len(inside) if inside else 100.0

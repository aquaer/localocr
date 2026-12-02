"""Ekspor hasil OCR: TXT, DOCX, JSON (dengan bbox & confidence), PDF searchable."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..config import Config
from ..core.models import DocumentResult
from ..core.source import DocumentSource
from .common import document_plain_text, overlay_words, page_flow, page_plain_text

log = logging.getLogger("localocr.export")

FORMATS = ("txt", "docx", "json", "pdf")


def export_txt(doc: DocumentResult, path: Path) -> Path:
    path.write_text(document_plain_text(doc) + "\n", encoding="utf-8")
    return path


def export_json(doc: DocumentResult, path: Path) -> Path:
    payload = {
        "format": "localocr/1",
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "mean_confidence": round(doc.mean_conf, 2),
        "text": document_plain_text(doc),
        **doc.to_dict(),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def export_docx(doc: DocumentResult, path: Path) -> Path:
    from docx import Document
    d = Document()
    for pi, page in enumerate(doc.pages):
        if pi:
            d.add_page_break()
        for item in page_flow(page):
            if item.kind == "paragraph":
                d.add_paragraph(" ".join(l.strip() for l in item.lines))
            else:
                grid = item.table.grid()
                t = d.add_table(rows=item.table.n_rows, cols=item.table.n_cols)
                t.style = "Table Grid"
                for r, row in enumerate(grid):
                    for c, txt in enumerate(row):
                        t.cell(r, c).text = txt
                d.add_paragraph("")
    d.save(str(path))
    return path


def export_pdf(doc: DocumentResult, path: Path, source: DocumentSource, cfg: Config) -> Path:
    """PDF searchable: gambar halaman + lapisan teks tak terlihat pada posisi kata."""
    import cv2
    import pymupdf as fitz
    from ..core.source import PDF_LOCK
    with PDF_LOCK:   # MuPDF tidak thread-safe; kunci re-entrant sehingga source.render boleh dipanggil di dalam
        return _write_pdf(doc, path, source, cfg, cv2, fitz)


def _write_pdf(doc, path, source, cfg, cv2, fitz) -> Path:
    out = fitz.open()
    font = fitz.Font("helv")
    for page in doc.pages:        # satu halaman dalam memori pada satu waktu (PDF ratusan halaman tetap aman)
        img, dpi_hint = source.render(page.index, cfg.pdf_dpi)
        dpi = dpi_hint if (dpi_hint and dpi_hint >= 72) else 300.0
        h, w = img.shape[:2]
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        k = 72.0 / dpi
        pg = out.new_page(width=w * k, height=h * k)
        pg.insert_image(pg.rect, stream=buf.tobytes())
        tw = fitz.TextWriter(pg.rect)
        for text, (x0, y0, x1, y1) in overlay_words(page):
            bw, bh = (x1 - x0) * k, (y1 - y0) * k
            if bw <= 0 or bh <= 0 or not text.strip():
                continue
            try:
                ln = font.text_length(text, fontsize=1)
            except Exception:
                continue
            if ln <= 0:
                continue
            fs = min(max(bw / ln, 2.0), bh * 3)
            tw.append((x0 * k, y1 * k - bh * 0.2), text, font=font, fontsize=fs)
        tw.write_text(pg, render_mode=3)  # 3 = tak terlihat, tetap bisa dicari/diseleksi
    out.save(str(path), garbage=3, deflate=True)
    out.close()
    return path


def export_document(doc: DocumentResult, base: Path, formats: list[str], source: Optional[DocumentSource] = None,
                    cfg: Optional[Config] = None) -> list[Path]:
    """Ekspor ke ``base``.<ext>. Mengembalikan daftar file yang ditulis."""
    cfg = cfg or Config.load()
    base.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        fmt = fmt.lower().strip()
        if fmt not in FORMATS:
            raise ValueError(f"Format ekspor tidak dikenal: {fmt} (pilih: {', '.join(FORMATS)})")
        target = base.with_name(base.name + "." + fmt)
        if fmt == "txt":
            written.append(export_txt(doc, target))
        elif fmt == "json":
            written.append(export_json(doc, target))
        elif fmt == "docx":
            written.append(export_docx(doc, target))
        elif fmt == "pdf":
            if source is None:
                raise ValueError("Ekspor PDF memerlukan file sumber (gambar/PDF asli).")
            written.append(export_pdf(doc, target, source, cfg))
    return written

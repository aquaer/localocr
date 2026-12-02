"""Pipeline OCR: sumber -> (text layer | preprocess -> engine -> layout) -> DocumentResult."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from ..config import Config
from ..errors import CorruptFileError, LocalOCRError, OutOfMemoryOCRError
from ..preprocessing.steps import PreprocessResult, preprocess
from .engine import OCREngine, RawWord, make_engine, parse_languages
from .layout import detect_tables, fill_tables, relayout_words
from .models import DocumentResult, Line, PageResult, Paragraph, Table, Word
from .source import DocumentSource

log = logging.getLogger("localocr.pipeline")

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]


class OCRPipeline:
    def __init__(self, cfg: Config, engine: Optional[OCREngine] = None):
        self.cfg = cfg
        self.engine = engine or make_engine(cfg)
        self.languages = parse_languages(cfg.languages)
        self.engine.check_languages(self.languages)

    # ------------------------------------------------------------------ file
    def process_file(self, path: str | Path, progress: Optional[ProgressFn] = None,
                     cancel: Optional[CancelFn] = None) -> DocumentResult:
        src = DocumentSource.from_path(path, self.cfg.max_megapixels)
        try:
            return self.process_source(src, progress, cancel)
        finally:
            src.close()

    def process_source(self, src: DocumentSource, progress: Optional[ProgressFn] = None,
                       cancel: Optional[CancelFn] = None) -> DocumentResult:
        doc = DocumentResult(src.name, self.engine.name, self.cfg.languages)
        n = src.page_count
        t0 = time.time()
        for i in range(n):
            if cancel and cancel():
                log.info("Dibatalkan pada halaman %d/%d", i + 1, n)
                break
            if progress:
                progress(i, n, f"{src.name}: halaman {i + 1}/{n}")
            doc.pages.append(self.process_page(src, i))
        if progress:
            progress(len(doc.pages), n, f"{src.name}: selesai")
        log.info("%s: %d halaman, conf rata-rata %.1f%%, %.1fs", src.name, len(doc.pages),
                 doc.mean_conf, time.time() - t0)
        return doc

    # ------------------------------------------------------------------ page
    def process_page(self, src: DocumentSource, index: int) -> PageResult:
        cfg = self.cfg
        try:
            if src.kind == "pdf" and cfg.prefer_pdf_text_layer:
                tl = src.text_layer_words(index, cfg.pdf_dpi)
                if tl is not None:
                    from .source import PDF_LOCK
                    with PDF_LOCK:
                        rect = src._pdf[index].rect
                    z = cfg.pdf_dpi / 72.0
                    return self._from_text_layer(index, int(rect.width * z), int(rect.height * z), tl)
            img, dpi_hint = src.render(index, cfg.pdf_dpi)
            return self.process_image(img, index, dpi_hint)
        except LocalOCRError:
            raise
        except MemoryError as e:
            raise OutOfMemoryOCRError(
                f"Memori tidak cukup saat memproses halaman {index + 1}. Tutup aplikasi lain, "
                "turunkan DPI PDF, atau perkecil gambar.") from e
        except cv2.error as e:
            if "memory" in str(e).lower():
                raise OutOfMemoryOCRError(f"Memori tidak cukup (OpenCV) pada halaman {index + 1}.") from e
            raise CorruptFileError(f"Halaman {index + 1} tidak bisa diproses: {e}") from e

    def process_image(self, img: np.ndarray, index: int = 0, dpi_hint: Optional[float] = None) -> PageResult:
        h, w = img.shape[:2]
        pre = preprocess(img, self.cfg.preprocess, dpi_hint)
        raw = self.engine.recognize(pre.image, self.languages)
        raw = relayout_words(raw, force=not self.engine.provides_layout)
        tables: list[Table] = []
        if self.cfg.detect_tables:
            tables = detect_tables(pre.image)
            fill_tables(tables, raw)
            for t in tables:  # petakan ke koordinat asli
                t.bbox = pre.to_original(t.bbox)
                for c in t.cells:
                    c.bbox = pre.to_original(c.bbox)
        paragraphs = _build_paragraphs(raw, pre.to_original)
        page = PageResult(index, w, h, paragraphs, tables, "ocr", pre.info)
        page.assign_line_ids()
        return page

    def _from_text_layer(self, index: int, w: int, h: int, tl) -> PageResult:
        raw = [RawWord(t, 100.0, b, blk, 0, ln) for t, b, blk, ln in tl]
        paragraphs = _build_paragraphs(raw, lambda b: b)
        page = PageResult(index, w, h, paragraphs, [], "text-layer", {"steps": ["pdf-text-layer"]})
        page.assign_line_ids()
        return page


def _build_paragraphs(raw: list[RawWord], to_orig: Callable) -> list[Paragraph]:
    """RawWord (block, par, line) -> Paragraph/Line/Word dengan urutan kemunculan dipertahankan."""
    order: list[tuple] = []
    paras: dict[tuple, dict[int, list[Word]]] = {}
    line_order: dict[tuple, list[int]] = {}
    for rw in raw:
        pk = (rw.block, rw.par)
        if pk not in paras:
            paras[pk] = {}
            line_order[pk] = []
            order.append(pk)
        if rw.line not in paras[pk]:
            paras[pk][rw.line] = []
            line_order[pk].append(rw.line)
        paras[pk][rw.line].append(Word(rw.text, rw.conf, to_orig(rw.bbox)))
    out: list[Paragraph] = []
    for pk in order:
        lines = []
        for ln in line_order[pk]:
            ws = sorted(paras[pk][ln], key=lambda w: w.bbox[0])
            lines.append(Line(ws))
        out.append(Paragraph(lines))
    return out

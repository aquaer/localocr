import cv2
import pymupdf
import pytest

from localocr.config import Config
from localocr.core.pipeline import OCRPipeline
from localocr.core.source import DocumentSource
from localocr.errors import (CorruptFileError, OutOfMemoryOCRError, UnsupportedLanguageError)
from localocr.evaluate import cer, wer
from localocr.export.common import document_plain_text

# (berkas, CER maksimum). Sampel sintetis relatif mudah -> ambang ketat untuk mendeteksi regresi.
CASES = [("clean_id.png", 0.005), ("clean_en.png", 0.005), ("two_col.png", 0.005), ("lowres.png", 0.01),
         ("photo.jpg", 0.01), ("skewed_noisy.png", 0.02), ("noisy_shadow.png", 0.02), ("scan.pdf", 0.005), ("textlayer.pdf", 0.0)]


@pytest.mark.parametrize("name,max_cer", CASES)
def test_cer_threshold(results, samples, name, max_cer):
    truth = (samples / (name.rsplit(".", 1)[0] + ".txt")).read_text(encoding="utf-8")
    text = document_plain_text(results(name))
    assert cer(truth, text) <= max_cer, text
    assert wer(truth, text) <= max_cer * 5 + 1e-9


def test_pdf_text_layer_used_and_scan_ocr(results):
    assert results("textlayer.pdf").pages[0].source == "text-layer"
    assert results("textlayer.pdf").pages[0].mean_conf == 100.0
    scan = results("scan.pdf")
    assert len(scan.pages) == 2 and all(p.source == "ocr" for p in scan.pages)


def test_text_layer_can_be_disabled(base_cfg, samples):
    cfg = Config.load()
    cfg.prefer_pdf_text_layer = False
    doc = OCRPipeline(cfg).process_file(samples / "textlayer.pdf")
    assert doc.pages[0].source == "ocr"


def test_two_columns_read_in_order(results):
    text = document_plain_text(results("two_col.png"))
    assert text.index("Koperasi desa") < text.index("Keuntungan koperasi") < text.index("Di banyak daerah") \
        < text.index("Tantangan utama")


def test_paragraph_structure(results):
    assert len(results("clean_id.png").pages[0].paragraphs) == 3


def test_confidence_values_in_range_and_flaggable(results):
    words = results("skewed_noisy.png").pages[0].words
    assert all(0 <= w.conf <= 100 for w in words)
    assert any(w.conf < 99 for w in words)


def test_table_detected_and_cells_filled(results, samples):
    page = results("table.png").pages[0]
    assert len(page.tables) == 1
    expected = [l.split("\t") for l in (samples / "table.tsv").read_text(encoding="utf-8").splitlines()]
    assert page.tables[0].grid() == expected


# ---- penanganan error --------------------------------------------------------------
def test_corrupt_image(pipeline, tmp_path):
    p = tmp_path / "rusak.png"
    p.write_bytes(b"ini bukan gambar sama sekali" * 20)
    with pytest.raises(CorruptFileError):
        pipeline.process_file(p)


def test_truncated_png(pipeline, samples, tmp_path):
    p = tmp_path / "terpotong.png"
    p.write_bytes((samples / "clean_id.png").read_bytes()[:5000])
    with pytest.raises(CorruptFileError):
        pipeline.process_file(p)


def test_corrupt_pdf_and_empty_file(pipeline, tmp_path):
    bad = tmp_path / "rusak.pdf"
    bad.write_bytes(b"%PDF-1.4\nsampah")
    with pytest.raises(CorruptFileError):
        pipeline.process_file(bad)
    empty = tmp_path / "kosong.png"
    empty.write_bytes(b"")
    with pytest.raises(CorruptFileError):
        pipeline.process_file(empty)


def test_missing_file_and_unsupported_ext(pipeline, tmp_path):
    with pytest.raises(CorruptFileError):
        pipeline.process_file(tmp_path / "tidak_ada.png")
    odd = tmp_path / "x.docx"
    odd.write_bytes(b"x")
    with pytest.raises(CorruptFileError):
        pipeline.process_file(odd)


def test_password_protected_pdf(pipeline, tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "rahasia")
    p = tmp_path / "terkunci.pdf"
    doc.save(str(p), encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    with pytest.raises(CorruptFileError, match="password"):
        pipeline.process_file(p)


def test_unsupported_language(base_cfg):
    cfg = Config.load()
    cfg.languages = "ind+xyz"
    with pytest.raises(UnsupportedLanguageError, match="xyz"):
        OCRPipeline(cfg)


def test_image_too_large_guard(samples):
    cfg = Config.load()
    cfg.max_megapixels = 0.5
    with pytest.raises(OutOfMemoryOCRError):
        OCRPipeline(cfg).process_file(samples / "clean_id.png")


def test_progress_and_cancel(pipeline, samples):
    calls = []
    doc = pipeline.process_file(samples / "scan.pdf", progress=lambda i, n, m: calls.append((i, n)),
                                cancel=lambda: len(calls) >= 1)
    assert len(doc.pages) == 1 and calls[0] == (0, 2)


def test_document_source_pages(samples):
    assert DocumentSource.from_path(samples / "scan.pdf").page_count == 2
    img, dpi = DocumentSource.from_path(samples / "clean_id.png").render(0)
    assert img.ndim == 3 and dpi == pytest.approx(300, abs=1)

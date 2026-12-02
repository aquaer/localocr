import json

import pymupdf
import pytest
from docx import Document

from localocr.config import Config
from localocr.core.edit import replace_word
from localocr.core.source import DocumentSource
from localocr.export import export_document
from localocr.export.common import document_plain_text


@pytest.fixture
def cfg():
    return Config()


def test_all_formats_written(tmp_path, results, samples, cfg):
    doc = results("clean_id.png")
    src = DocumentSource.from_path(samples / "clean_id.png")
    paths = export_document(doc, tmp_path / "out", ["txt", "docx", "json", "pdf"], src, cfg)
    assert [p.suffix for p in paths] == [".txt", ".docx", ".json", ".pdf"]
    assert all(p.stat().st_size > 500 for p in paths)


def test_txt_and_json(tmp_path, results, cfg):
    doc = results("clean_en.png")
    txt, js = export_document(doc, tmp_path / "o", ["txt", "json"], None, cfg)
    assert txt.read_text(encoding="utf-8").strip() == document_plain_text(doc).strip()
    data = json.loads(js.read_text(encoding="utf-8"))
    w = data["pages"][0]["paragraphs"][0]["lines"][0]["words"][0]
    assert set(w) == {"text", "conf", "bbox"} and len(w["bbox"]) == 4 and 0 <= w["conf"] <= 100
    assert data["text"].startswith("Optical character recognition")
    assert data["format"] == "localocr/1"


def test_docx_paragraphs_and_table(tmp_path, results, cfg):
    (path,) = export_document(results("clean_id.png"), tmp_path / "a", ["docx"], None, cfg)
    paras = [p.text for p in Document(str(path)).paragraphs if p.text.strip()]
    assert len(paras) == 3 and paras[0].startswith("Pada tahun 2023") and "\n" not in paras[0]
    (tpath,) = export_document(results("table.png"), tmp_path / "t", ["docx"], None, cfg)
    d = Document(str(tpath))
    assert len(d.tables) == 1
    t = d.tables[0]
    assert (len(t.rows), len(t.columns)) == (5, 4)
    assert t.cell(2, 1).text == "Minyak Goreng" and t.cell(4, 3).text == "Rp142.000"


def test_searchable_pdf_finds_text_at_right_place(tmp_path, results, samples, cfg):
    doc = results("clean_id.png")
    (path,) = export_document(doc, tmp_path / "s", ["pdf"], DocumentSource.from_path(samples / "clean_id.png"), cfg)
    pdf = pymupdf.open(str(path))
    page = pdf[0]
    assert "produksi padi nasional" in page.get_text()
    assert page.get_images()                                  # gambar halaman tetap ada
    hits = page.search_for("Sulawesi")
    assert hits
    # posisi harus cocok dengan kotak kata hasil OCR (px 300 DPI -> poin)
    word = next(w for w in doc.pages[0].words if w.text.startswith("Sulawesi"))
    k = 72 / 300
    r = hits[0]
    assert abs(r.x0 - word.bbox[0] * k) < 8 and abs(r.y0 - word.bbox[1] * k) < 12


def test_manual_edits_used_in_every_format(tmp_path, results, samples, cfg):
    import copy
    doc = copy.deepcopy(results("clean_en.png"))
    page = doc.pages[0]
    replace_word(page, 0, 0, "OPTIKAL")
    assert page.edited is not None
    paths = export_document(doc, tmp_path / "e", ["txt", "docx", "pdf"],
                            DocumentSource.from_path(samples / "clean_en.png"), cfg)
    assert paths[0].read_text(encoding="utf-8").startswith("OPTIKAL character recognition")
    assert Document(str(paths[1])).paragraphs[0].text.startswith("OPTIKAL")
    assert pymupdf.open(str(paths[2]))[0].search_for("OPTIKAL")


def test_unknown_format(tmp_path, results, cfg):
    with pytest.raises(ValueError):
        export_document(results("clean_en.png"), tmp_path / "x", ["xls"], None, cfg)
    with pytest.raises(ValueError):   # PDF butuh sumber
        export_document(results("clean_en.png"), tmp_path / "x", ["pdf"], None, cfg)

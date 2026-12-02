import pytest

from localocr.core.edit import replace_word
from localocr.errors import WrongPasswordError
from localocr.export.common import document_plain_text
from localocr.storage.db import Database


@pytest.fixture
def doc(results):
    import copy
    return copy.deepcopy(results("clean_id.png"))


def test_roundtrip_and_source_bytes(tmp_path, doc, samples):
    db = Database(tmp_path / "t.db")
    src = (samples / "clean_id.png").read_bytes()
    doc_id = db.add_document(doc, src)
    back, src2 = db.get_document(doc_id)
    assert back.to_dict() == doc.to_dict()
    assert src2 == src
    assert db.list_documents()[0]["name"] == "clean_id.png"


def test_full_text_search(tmp_path, doc):
    db = Database(tmp_path / "t.db")
    assert db.fts
    db.add_document(doc, None)
    assert [r["name"] for r in db.search("padi")] == ["clean_id.png"]
    assert db.search("Sulawesi sela")            # awalan + beberapa kata (AND)
    assert db.search("kata_yang_tidak_ada") == []
    assert db.search('"; DROP TABLE documents; --') == []   # input aneh tidak merusak query
    assert len(db.list_documents()) == 1


def test_update_after_correction_is_searchable(tmp_path, doc):
    db = Database(tmp_path / "t.db")
    doc_id = db.add_document(doc, None)
    replace_word(doc.pages[0], 0, 0, "KOREKSIUNIK")
    db.update_document(doc)
    assert db.search("koreksiunik")
    back, _ = db.get_document(doc_id)
    assert "KOREKSIUNIK" in document_plain_text(back)


def test_delete(tmp_path, doc):
    db = Database(tmp_path / "t.db")
    doc_id = db.add_document(doc, b"x")
    db.delete_document(doc_id)
    assert db.list_documents() == [] and db.search("padi") == []
    with pytest.raises(KeyError):
        db.get_document(doc_id)


def test_encryption(tmp_path, doc, samples):
    path = tmp_path / "enc.db"
    db = Database(path, password="rahasia-123")
    assert db.encrypted
    doc_id = db.add_document(doc, (samples / "clean_id.png").read_bytes())
    db.close()
    raw = path.read_bytes()
    for needle in (b"Pada tahun 2023", b"clean_id.png", b"produksi", b"\x89PNG"):
        assert needle not in raw, needle
    with pytest.raises(WrongPasswordError):
        Database(path)
    with pytest.raises(WrongPasswordError):
        Database(path, password="salah")
    db2 = Database(path, password="rahasia-123")
    back, src = db2.get_document(doc_id)
    assert back.to_dict() == doc.to_dict() and src.startswith(b"\x89PNG")
    assert [r["name"] for r in db2.search("padi nasional")] == ["clean_id.png"]
    assert db2.search("tidakada") == []


def test_plain_db_does_contain_text(tmp_path, doc):
    """Kontrol untuk tes enkripsi: tanpa password teks memang terbaca di file (tes di atas bermakna)."""
    path = tmp_path / "plain.db"
    db = Database(path)
    db.add_document(doc, None)
    db.close()
    assert b"produksi" in path.read_bytes() or b"clean_id.png" in path.read_bytes()

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6.QtGui", reason="PySide6 atau library sistem Qt (libEGL, dll.) tidak tersedia",
                    exc_type=ImportError)

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QTextCursor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from localocr.config import Config  # noqa: E402
from localocr.export.common import document_plain_text  # noqa: E402
from localocr.gui.main_window import MainWindow  # noqa: E402
from localocr.storage.db import Database  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, tmp_path, monkeypatch, pipeline):
    monkeypatch.setattr(Config, "save", lambda self, path=None: None)
    cfg = Config.load()
    cfg.data_dir = str(tmp_path)
    w = MainWindow(cfg, Database(tmp_path / "gui.db"))
    w.pipeline = pipeline            # pakai engine yang sudah ada (hemat waktu)
    w.pipeline.cfg = cfg
    w.resize(1400, 850)
    w.show()
    yield w
    w.close()          # closeEvent menyimpan koreksi lalu menutup database


def run_and_wait(app, w, path):
    w.run_ocr([path])
    while w.worker.isRunning():
        app.processEvents()
        QTest.qWait(20)
    app.processEvents()
    QTest.qWait(50)
    app.processEvents()


def test_ocr_via_worker_loads_document_and_history(app, win, samples):
    run_and_wait(app, win, samples / "skewed_noisy.png")
    assert win.doc is not None and win.page is not None
    assert win.editor.toPlainText().startswith("Laporan keuangan semester")
    assert win.history.count() == 1 and "skewed_noisy.png" in win.history.item(0).text()
    assert "Hal 1/1" in win.page_label.text()
    assert not win.failures


def test_low_confidence_words_are_highlighted(app, win, samples):
    run_and_wait(app, win, samples / "skewed_noisy.png")
    thr = win.cfg.confidence_threshold
    expected = sum(1 for w in win.page.words if w.conf < thr)
    assert expected > 0
    assert len(win.editor.extraSelections()) == expected


def test_click_word_on_image_selects_it_in_editor(app, win, samples):
    run_and_wait(app, win, samples / "clean_id.png")
    page = win.page
    line = page.lines[2]
    word = line.words[3]
    x0, y0, x1, y1 = word.bbox
    scene_pt = win.view.mapFromScene((x0 + x1) / 2, (y0 + y1) / 2)
    QTest.mouseClick(win.view.viewport(), Qt.LeftButton, Qt.NoModifier, scene_pt)
    app.processEvents()
    assert win.editor.textCursor().selectedText() == word.text
    assert win.view._sel, "kotak biru penanda harus muncul"


def test_cursor_in_editor_highlights_word_on_image(app, win, samples):
    run_and_wait(app, win, samples / "clean_id.png")
    line = win.page.lines[1]
    block = win.editor.document().findBlockByNumber(1)       # blok 1 = baris OCR ke-1 (paragraf 1)
    toks = line.text.split()
    pos = block.position() + line.text.index(toks[2]) + 1
    cur = win.editor.textCursor(); cur.setPosition(pos); win.editor.setTextCursor(cur)
    app.processEvents()
    assert win.view._sel
    r = win.view._sel[0].rect()
    x0, y0, x1, y1 = line.words[2].bbox
    assert abs(r.x() - (x0 - 2)) < 1 and abs(r.y() - (y0 - 2)) < 1


def test_edit_persists_and_survives_reload_from_history(app, win, samples):
    run_and_wait(app, win, samples / "clean_en.png")
    cur = win.editor.textCursor()
    cur.setPosition(0); cur.movePosition(QTextCursor.EndOfWord, QTextCursor.KeepAnchor)
    cur.insertText("DIKOREKSI")
    win.save_corrections()
    assert win.page.edited is not None and win.page.edited[0].text.startswith("DIKOREKSI")
    # buka ulang dari riwayat (DB)
    win.editor.clear(); win.doc = None
    win.open_history_item(win.history.item(0))
    assert win.editor.toPlainText().startswith("DIKOREKSI")
    assert document_plain_text(win.doc).startswith("DIKOREKSI")
    # word yang diedit tidak lagi di-highlight; baris lain tetap
    assert win.db.search("dikoreksi")


def test_line_mapping_survives_inserted_lines(app, win, samples):
    run_and_wait(app, win, samples / "clean_id.png")
    cur = win.editor.textCursor()
    cur.setPosition(0); cur.insertText("BARIS BARU\n")           # sisip di atas
    app.processEvents()
    items = win.editor_items()
    assert items[0].text.startswith("BARIS BARU")
    ids = [i.line_id for i in items if i.line_id is not None]
    assert ids == sorted(ids) and len(ids) == len(win.page.lines)    # semua baris lama tetap terpetakan
    win.save_corrections()
    assert win.page.edited[0].line_id in (None, 0)


def test_suggestions_apply_changes_text_only_when_applied(app, win, samples):
    run_and_wait(app, win, samples / "clean_id.png")
    w = win.page.lines[0].words[1]
    w.text, w.conf = "tahun", 60
    win.page.lines[0].words[2].text = "2O23,"
    win.fill_editor(win.page)
    before = win.editor.toPlainText()
    win.find_suggestions()
    assert any(s.original == "2O23," for s in win.suggestions)
    assert win.editor.toPlainText() == before                      # belum diterapkan
    win.sugg_list.setCurrentRow([s.original for s in win.suggestions].index("2O23,"))
    win.apply_selected_suggestion()
    assert "2023," in win.editor.toPlainText() and "2O23," not in win.editor.toPlainText()


def test_preprocess_view_and_toggle(app, win, samples):
    run_and_wait(app, win, samples / "skewed_noisy.png")
    win.a_pre.setChecked(True); win.redraw_page()
    assert "preprocessing" in win.status_label.text().lower() and "deskew" in win.status_label.text()
    win.a_pre.setChecked(False); win.redraw_page()
    win.a_pre_on.setChecked(False); win.toggle_preprocess()
    assert win.cfg.preprocess.enabled is False


def test_failed_file_reported_not_crashing(app, win, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    bad = tmp_path / "rusak.png"
    bad.write_bytes(b"bukan gambar" * 10)
    run_and_wait(app, win, bad)
    assert win.doc is None and win.failures and "rusak.png" in shown[0]


def test_multi_page_navigation_and_screenshot(app, win, samples, tmp_path):
    run_and_wait(app, win, samples / "scan.pdf")
    assert len(win.doc.pages) == 2
    win.show_page(1)
    assert "Hal 2/2" in win.page_label.text() and win.editor.toPlainText().startswith("Optical character")
    assert not win.a_next.isEnabled() and win.a_prev.isEnabled()
    win.show_page(0)
    win.search.setText("sulawesi")
    assert win.history.count() == 1
    win.search.setText("zzzz")
    assert win.history.count() == 0
    win.search.setText("")
    win.grab().save(os.environ.get("GUI_SHOT", str(tmp_path / "gui.png")))


def test_deleting_open_doc_does_not_wipe_next_doc(app, win, samples, monkeypatch):
    """Regresi: flag 'dirty' basi dari editor yang dikosongkan tidak boleh menimpa dokumen berikutnya."""
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    run_and_wait(app, win, samples / "clean_en.png")
    run_and_wait(app, win, samples / "clean_id.png")
    assert win.history.count() == 2
    names = [win.history.item(i).text().split("\n")[0] for i in range(2)]
    win.delete_history_item(win.history.item(names.index("clean_id.png")))     # hapus dokumen yang sedang terbuka
    assert win.doc is None and win.history.count() == 1
    win.open_history_item(win.history.item(0))
    assert win.editor.toPlainText().startswith("Optical character recognition")
    assert win.page.edited is None

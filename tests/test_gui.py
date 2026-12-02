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


def spin(app, seconds=0.0, cond=None):
    """Putar event loop dengan time.sleep. JANGAN pakai QTest.qWait dalam loop: ia menahan GIL dan membuat
    thread OCR kelaparan (tes jadi 5-10x lebih lambat; aplikasi asli dengan app.exec() tidak terpengaruh)."""
    import time
    t0 = time.time()
    while (cond is not None and not cond()) or (cond is None and time.time() - t0 < seconds):
        app.processEvents()
        time.sleep(0.02)
        assert time.time() - t0 < 120, "timeout"
    app.processEvents()


def run_and_wait(app, w, path):
    w.run_ocr([path])
    spin(app, cond=lambda: not w.worker.isRunning())
    spin(app, 0.1)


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


# ======================================================================== bulk (banyak file)
def wait_until(app, cond, timeout=90.0):
    spin(app, cond=cond)


def batch_files(tmp_path, samples):
    bad = tmp_path / "rusak.png"
    bad.write_bytes(b"bukan gambar" * 10)
    return [samples / "clean_id.png", bad, samples / "clean_en.png", samples / "two_col.png"]


def test_bulk_queue_shows_status_per_file(app, win, samples, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    win.cfg.workers = 2
    win.run_ocr(batch_files(tmp_path, samples))
    wait_until(app, lambda: not win.worker.isRunning() and win.history.count() == 3)
    status = [win.queue.topLevelItem(i).text(1) for i in range(4)]
    assert status == ["✔ Selesai", "✖ Gagal", "✔ Selesai", "✔ Selesai"]
    assert win.queue.topLevelItem(1).toolTip(1)                                # alasan gagal tersedia
    assert [win.queue.topLevelItem(i).text(2) for i in (0, 2, 3)] == ["1", "1", "1"]
    assert all(win.queue.topLevelItem(i).text(3).endswith("%") for i in (0, 2, 3))
    assert len(win.failures) == 1 and "rusak.png" in win.failures[0]
    assert "3 berhasil, 1 gagal" in win.status_label.text()
    assert len(win.queue_doc_ids()) == 3


def test_open_any_finished_doc_from_queue(app, win, samples, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    win.run_ocr(batch_files(tmp_path, samples))
    wait_until(app, lambda: not win.worker.isRunning() and win.history.count() == 3)
    win.open_queue_item(win.queue.topLevelItem(3))                              # two_col.png
    assert win.doc.name == "two_col.png" and win.editor.toPlainText().startswith("Koperasi desa")
    win.open_queue_item(win.queue.topLevelItem(1))                              # baris gagal: tidak melakukan apa-apa
    assert win.doc.name == "two_col.png"
    win.open_queue_item(win.queue.topLevelItem(2))
    assert win.editor.toPlainText().startswith("Optical character recognition")


def test_bulk_export_unique_names_and_isolated_failures(app, win, samples, tmp_path, monkeypatch):
    import docx
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    import shutil
    (tmp_path / "sub").mkdir()
    shutil.copy(samples / "clean_en.png", tmp_path / "sub" / "clean_en.png")
    files = batch_files(tmp_path, samples) + [tmp_path / "sub" / "clean_en.png"]   # path berbeda, nama dokumen kembar
    win.run_ocr(files)
    wait_until(app, lambda: not win.worker.isRunning() and win.history.count() == 4)
    ids = win.queue_doc_ids()
    assert len(ids) == 4
    out = tmp_path / "hasil"
    written, problems = win.export_documents(ids, out, ["txt", "docx", "pdf"])
    assert not problems and len(written) == 12
    assert sorted(p.name for p in out.glob("*.txt")) == ["clean_en.txt", "clean_en_2.txt", "clean_id.txt", "two_col.txt"]
    assert docx.Document(str(out / "two_col.docx")).paragraphs[0].text.startswith("Koperasi")
    # satu dokumen hilang dari DB -> yang lain tetap diekspor, masalah dilaporkan
    win.db.delete_document(ids[0])
    out2 = tmp_path / "hasil2"
    written2, problems2 = win.export_documents(ids, out2, ["txt"])
    assert len(written2) == 3 and len(problems2) == 1


def test_bulk_export_includes_manual_corrections(app, win, samples, tmp_path):
    win.run_ocr([samples / "clean_en.png", samples / "clean_id.png"])
    wait_until(app, lambda: not win.worker.isRunning() and win.history.count() == 2)
    win.open_queue_item(win.queue.topLevelItem(0))
    cur = win.editor.textCursor()
    cur.setPosition(0); cur.movePosition(QTextCursor.EndOfWord, QTextCursor.KeepAnchor); cur.insertText("DIKOREKSI")
    win.save_corrections()
    written, problems = win.export_documents(win.queue_doc_ids(), tmp_path / "o", ["txt"])
    assert not problems
    assert (tmp_path / "o" / "clean_en.txt").read_text(encoding="utf-8").startswith("DIKOREKSI")


def test_history_multiselect_delete(app, win, samples, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    win.run_ocr([samples / "clean_id.png", samples / "clean_en.png", samples / "two_col.png"])
    wait_until(app, lambda: not win.worker.isRunning() and win.history.count() == 3)
    assert len(win.selected_history_ids()) == 0
    win.history.item(0).setSelected(True); win.history.item(2).setSelected(True)
    assert len(win.selected_history_ids()) == 2
    kept = win.history.item(1).data(Qt.UserRole)
    win.delete_history_items(win.history.selectedItems())
    assert win.history.count() == 1 and win.history.item(0).data(Qt.UserRole) == kept
    assert [win.queue.topLevelItem(i).text(1) for i in range(3)].count("🗑 Dihapus") == 2


def test_files_added_while_running_are_queued_not_rejected(app, win, samples):
    win.run_ocr([samples / "clean_id.png", samples / "clean_en.png"])
    win.run_ocr([samples / "two_col.png"])               # batch masih berjalan
    assert win._pending == [samples / "two_col.png"]
    wait_until(app, lambda: win.history.count() == 3 and not win.worker.isRunning())
    assert win._pending == []
    assert sorted(win.history.item(i).text().split("\n")[0] for i in range(3)) == ["clean_en.png", "clean_id.png", "two_col.png"]


def test_cancel_marks_remaining_rows(app, win, samples):
    win.cfg.workers = 1
    win.run_ocr([samples / "clean_id.png", samples / "clean_en.png", samples / "two_col.png", samples / "scan.pdf"])
    wait_until(app, lambda: win.history.count() >= 1)
    win.cancel_ocr()
    wait_until(app, lambda: not win.worker.isRunning())
    states = [win.queue.topLevelItem(i).text(1) for i in range(4)]
    assert "⊘ Dibatalkan" in states and "✔ Selesai" in states
    assert "⏳ Menunggu" not in states and "⚙ Memproses" not in states

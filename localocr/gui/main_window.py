"""Jendela utama LocalOCR."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (QApplication, QDockWidget, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QSplitter, QTextEdit, QToolBar, QVBoxLayout, QWidget)

from ..config import Config
from ..core.edit import replace_word
from ..core.models import DocumentResult, EditedItem, PageResult
from ..core.pipeline import OCRPipeline
from ..core.source import DocumentSource, SUPPORTED_EXTS, is_supported
from ..errors import LocalOCRError
from ..evaluate import accuracy_pct, cer, normalize, wer
from ..export import export_document
from ..export.common import document_plain_text, page_items
from ..postprocess import SpellSuggester, Suggestion
from ..preprocessing.steps import preprocess
from ..storage.db import Database
from .widgets import ExportDialog, LineData, PageView, SettingsDialog

log = logging.getLogger("localocr.gui")
_TOKEN = re.compile(r"\S+")


class OcrWorker(QThread):
    """Menjalankan OCR di thread terpisah agar GUI tetap responsif."""
    progress = Signal(int, int, str)
    doc_done = Signal(object, object)    # DocumentResult, bytes file sumber
    file_failed = Signal(str, str)

    def __init__(self, pipeline: OCRPipeline, paths: list[Path], parent=None):
        super().__init__(parent)
        self.pipeline, self.paths = pipeline, paths
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        total = len(self.paths)
        for k, p in enumerate(self.paths):
            if self._cancel:
                break
            try:
                data = Path(p).read_bytes()
                src = DocumentSource(data, Path(p).name, self.pipeline.cfg.max_megapixels)
                try:
                    doc = self.pipeline.process_source(
                        src, lambda i, n, m, k=k: self.progress.emit(k, total, f"[{k + 1}/{total}] {m}"),
                        lambda: self._cancel)
                finally:
                    src.close()
                self.doc_done.emit(doc, data)
            except (LocalOCRError, OSError) as e:
                log.warning("Gagal: %s: %s", p, e)
                self.file_failed.emit(str(p), str(e))
            except Exception as e:  # jangan biarkan thread mati diam-diam
                log.exception("Error tak terduga pada %s", p)
                self.file_failed.emit(str(p), f"Error tak terduga: {e}")


class MainWindow(QMainWindow):
    def __init__(self, cfg: Config, db: Database):
        super().__init__()
        self.cfg, self.db = cfg, db
        self.setWindowTitle("LocalOCR — OCR offline")
        self.resize(1400, 850)
        self.setAcceptDrops(True)
        self.pipeline: Optional[OCRPipeline] = None
        self.worker: Optional[OcrWorker] = None
        self.doc: Optional[DocumentResult] = None
        self.src: Optional[DocumentSource] = None
        self.page_idx = 0
        self.page_img = None
        self.suggester: Optional[SpellSuggester] = None
        self.suggestions: list[Suggestion] = []
        self._ud_refs: list[LineData] = []
        self._loading = False
        self._dirty = False
        self._editor_page: Optional[PageResult] = None   # halaman yang isinya sedang ada di editor

        # -- tengah: gambar | editor + saran -----------------------------------------
        self.view = PageView()
        self.view.word_clicked.connect(self.on_word_clicked)
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText("Hasil OCR muncul di sini. Seret file/folder ke jendela atau gunakan tombol Buka.")
        self.editor.cursorPositionChanged.connect(self.on_cursor_moved)
        self.editor.textChanged.connect(self.on_text_changed)
        self.hl_timer = QTimer(self, singleShot=True, interval=150)
        self.hl_timer.timeout.connect(self.refresh_highlights)
        self.sugg_list = QListWidget()
        self.sugg_list.itemDoubleClicked.connect(lambda _: self.apply_selected_suggestion())
        sbtn = QHBoxLayout()
        for text, fn in [("Cari saran ejaan", self.find_suggestions), ("Terapkan", self.apply_selected_suggestion),
                         ("Terapkan semua", self.apply_all_suggestions), ("Abaikan", self.ignore_suggestion)]:
            b = QPushButton(text); b.clicked.connect(fn); sbtn.addWidget(b)
        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(0, 0, 0, 0)
        self.legend = QLabel(); rl.addWidget(self.legend)
        rl.addWidget(self.editor, 3)
        rl.addWidget(QLabel("Saran koreksi (tidak diterapkan otomatis):"))
        rl.addWidget(self.sugg_list, 1); rl.addLayout(sbtn)
        split = QSplitter(); split.addWidget(self.view); split.addWidget(right); split.setSizes([800, 600])
        self.setCentralWidget(split)

        # -- riwayat (dock kiri) ------------------------------------------------------------
        self.search = QLineEdit(); self.search.setPlaceholderText("Cari di riwayat (teks penuh)…")
        self.search.textChanged.connect(self.refresh_history)
        self.history = QListWidget()
        self.history.itemDoubleClicked.connect(self.open_history_item)
        self.history.setContextMenuPolicy(Qt.CustomContextMenu)
        self.history.customContextMenuRequested.connect(self.history_menu)
        hw = QWidget(); hl = QVBoxLayout(hw); hl.addWidget(self.search); hl.addWidget(self.history)
        self.dock = QDockWidget("Riwayat", self); self.dock.setWidget(hw)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dock)

        self._build_actions()
        self.progress_bar = QProgressBar(); self.progress_bar.setMaximumWidth(260); self.progress_bar.hide()
        self.status_label = QLabel("Siap.")
        self.statusBar().addWidget(self.status_label, 1)
        self.statusBar().addPermanentWidget(self.progress_bar)
        self.refresh_history()
        self.update_legend()

    # ===================================================================== aksi / menu
    def _build_actions(self) -> None:
        def act(text, fn, shortcut=None, checkable=False, checked=False):
            a = QAction(text, self); a.triggered.connect(fn)
            if shortcut:
                a.setShortcut(shortcut)
            a.setCheckable(checkable); a.setChecked(checked)
            return a
        self.a_open = act("Buka file…", self.open_files_dialog, QKeySequence.Open)
        self.a_folder = act("Buka folder (batch)…", self.open_folder_dialog)
        self.a_save = act("Simpan koreksi", self.save_corrections, QKeySequence.Save)
        self.a_export = act("Ekspor…", self.export_dialog, "Ctrl+E")
        self.a_prev = act("◀ Halaman", lambda: self.show_page(self.page_idx - 1), "PgUp")
        self.a_next = act("Halaman ▶", lambda: self.show_page(self.page_idx + 1), "PgDown")
        self.a_fit = act("Pas layar", self.view.fit, "Ctrl+0")
        self.a_boxes = act("Kotak semua kata", self.redraw_page, checkable=True)
        self.a_pre = act("Lihat hasil preprocessing", self.redraw_page, checkable=True)
        self.a_pre_on = act("Preprocessing aktif", self.toggle_preprocess, checkable=True, checked=self.cfg.preprocess.enabled)
        self.a_redo = act("OCR ulang dokumen", self.redo_ocr)
        self.a_report = act("Laporan akurasi…", self.accuracy_report)
        self.a_settings = act("Pengaturan…", self.settings_dialog)
        self.a_cancel = act("Batalkan OCR", self.cancel_ocr)

        tb = QToolBar("Utama"); tb.setMovable(False); self.addToolBar(tb)
        for a in (self.a_open, self.a_folder, self.a_save, self.a_export): tb.addAction(a)
        tb.addSeparator()
        for a in (self.a_prev, self.a_next): tb.addAction(a)
        self.page_label = QLabel("  –  "); tb.addWidget(self.page_label)
        tb.addSeparator()
        for a in (self.a_fit, self.a_boxes, self.a_pre, self.a_pre_on, self.a_redo, self.a_report, self.a_settings):
            tb.addAction(a)
        tb.addAction(self.a_cancel)
        self.a_cancel.setEnabled(False)

        m = self.menuBar().addMenu("&Berkas")
        for a in (self.a_open, self.a_folder, self.a_save, self.a_export): m.addAction(a)
        m.addSeparator(); m.addAction("Keluar", self.close, "Ctrl+Q")
        m2 = self.menuBar().addMenu("&Alat")
        for a in (self.a_redo, self.a_report, self.a_settings): m2.addAction(a)

    # ===================================================================== input / OCR
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.run_ocr(self.collect([u.toLocalFile() for u in e.mimeData().urls()]))

    @staticmethod
    def collect(items: list[str]) -> list[Path]:
        out: list[Path] = []
        for it in items:
            p = Path(it)
            if p.is_dir():
                out += sorted(f for f in p.rglob("*") if f.is_file() and is_supported(f))
            elif p.is_file():
                out.append(p)
        return out

    def open_files_dialog(self):
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "Buka gambar/PDF", "", f"Gambar & PDF ({exts})")
        if files:
            self.run_ocr(self.collect(files))

    def open_folder_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "Pilih folder berisi gambar/PDF")
        if d:
            self.run_ocr(self.collect([d]))

    def get_pipeline(self) -> Optional[OCRPipeline]:
        if self.pipeline is None:
            try:
                self.pipeline = OCRPipeline(self.cfg)
            except LocalOCRError as e:
                QMessageBox.critical(self, "Engine OCR", str(e))
                return None
        return self.pipeline

    def run_ocr(self, paths: list[Path]) -> None:
        if not paths:
            self.status_label.setText("Tidak ada file yang didukung.")
            return
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "LocalOCR", "OCR sedang berjalan. Tunggu atau batalkan dulu.")
            return
        pipe = self.get_pipeline()
        if pipe is None:
            return
        self.commit_editor()
        self.failures: list[str] = []
        self.worker = OcrWorker(pipe, paths, self)
        self.worker.progress.connect(self.on_progress)
        self.worker.doc_done.connect(self.on_doc_done)
        self.worker.file_failed.connect(self.on_file_failed)
        self.worker.finished.connect(self.on_ocr_finished)
        self._first_loaded = False
        self.progress_bar.setRange(0, len(paths)); self.progress_bar.setValue(0); self.progress_bar.show()
        self.a_cancel.setEnabled(True)
        self.worker.start()

    def cancel_ocr(self):
        if self.worker:
            self.worker.cancel()
            self.status_label.setText("Membatalkan…")

    def on_progress(self, k: int, total: int, msg: str):
        self.progress_bar.setRange(0, total); self.progress_bar.setValue(k)
        self.status_label.setText(msg)

    def on_doc_done(self, doc: DocumentResult, data: bytes):
        self.db.add_document(doc, data)
        self.refresh_history()
        if not self._first_loaded:       # tampilkan dokumen pertama; sisanya ada di riwayat
            self._first_loaded = True
            self.load_document(doc, data)

    def on_file_failed(self, path: str, msg: str):
        self.failures.append(f"{Path(path).name}: {msg}")

    def on_ocr_finished(self):
        self.progress_bar.hide(); self.a_cancel.setEnabled(False)
        self.status_label.setText("Selesai." if not self.failures else f"Selesai dengan {len(self.failures)} kegagalan.")
        if self.failures:
            QMessageBox.warning(self, "Sebagian file gagal", "\n\n".join(self.failures))

    def redo_ocr(self):
        if self.doc is None or self.src is None:
            return
        pipe = self.get_pipeline()
        if pipe is None:
            return
        if QMessageBox.question(self, "OCR ulang", "OCR ulang akan membuang koreksi manual dokumen ini. Lanjutkan?") \
                != QMessageBox.Yes:
            return
        old_id = self.doc.doc_id
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            doc = pipe.process_source(self.src)
        except LocalOCRError as e:
            QMessageBox.critical(self, "OCR ulang gagal", str(e))
            return
        finally:
            QApplication.restoreOverrideCursor()
        data = self.src.data
        doc.name = self.doc.name
        if old_id is not None:
            self.db.delete_document(old_id)
        self.db.add_document(doc, data)
        self.refresh_history()
        self.load_document(doc, data)

    def toggle_preprocess(self):
        self.cfg.preprocess.enabled = self.a_pre_on.isChecked()
        self.cfg.save()
        self.pipeline = None
        self.status_label.setText("Preprocessing " + ("aktif" if self.cfg.preprocess.enabled else "NONAKTIF") +
                                  " — berlaku untuk OCR berikutnya (atau pilih 'OCR ulang dokumen').")
        self.redraw_page()

    # ===================================================================== dokumen / halaman
    def load_document(self, doc: DocumentResult, data: Optional[bytes]) -> None:
        self.commit_editor()
        if self.src:
            self.src.close()
        self.doc = doc
        self.src = None
        if data:
            try:
                self.src = DocumentSource(data, doc.name, self.cfg.max_megapixels)
            except LocalOCRError as e:
                log.warning("Sumber tidak bisa dibuka ulang: %s", e)
        self.suggestions = []; self.sugg_list.clear()
        self.show_page(0)
        self.setWindowTitle(f"LocalOCR — {doc.name}")

    @property
    def page(self) -> Optional[PageResult]:
        if self.doc and 0 <= self.page_idx < len(self.doc.pages):
            return self.doc.pages[self.page_idx]
        return None

    def show_page(self, idx: int) -> None:
        if not self.doc or not (0 <= idx < len(self.doc.pages)):
            return
        self.commit_editor()
        self.page_idx = idx
        self.page_img = None
        page = self.page
        if self.src is not None:
            try:
                self.page_img, _ = self.src.render(page.index, self.cfg.pdf_dpi)
            except LocalOCRError as e:
                self.status_label.setText(str(e))
        self.page_label.setText(f"  Hal {idx + 1}/{len(self.doc.pages)}  ")
        self.a_prev.setEnabled(idx > 0); self.a_next.setEnabled(idx < len(self.doc.pages) - 1)
        self.fill_editor(page)
        self.redraw_page()
        self.refresh_suggestion_list()
        self.update_status()

    def redraw_page(self) -> None:
        page = self.page
        if page is None:
            self.view.set_page(None, None, self.cfg.confidence_threshold)
            return
        img, show_pre = self.page_img, self.a_pre.isChecked()
        if img is not None and show_pre:
            pre = preprocess(img, self.cfg.preprocess, None)
            self.view.set_page(pre.image, None, self.cfg.confidence_threshold)   # kotak disembunyikan (koordinat beda)
            self.status_label.setText("Menampilkan hasil preprocessing: " + (", ".join(pre.info["steps"]) or "tanpa perubahan"))
            return
        self.view.set_page(img, page, self.cfg.confidence_threshold, self.a_boxes.isChecked())

    # ===================================================================== editor
    def fill_editor(self, page: PageResult) -> None:
        self._loading = True
        items = page_items(page)
        self.editor.setPlainText("\n".join(i.text for i in items))
        self._ud_refs = []
        doc = self.editor.document()
        for n, it in enumerate(items):
            ud = LineData(it.line_id)
            self._ud_refs.append(ud)
            doc.findBlockByNumber(n).setUserData(ud)
        self.editor.document().clearUndoRedoStacks()
        self._editor_page = page
        self._loading = False
        self._dirty = False
        self.refresh_highlights()

    def editor_items(self) -> list[EditedItem]:
        out = []
        b = self.editor.document().begin()
        while b.isValid():
            ud = b.userData()
            out.append(EditedItem(b.text(), ud.line_id if isinstance(ud, LineData) else None))
            b = b.next()
        return out

    def commit_editor(self) -> None:
        """Simpan isi editor ke halaman yang MEMILIKI isi editor itu (bukan sekadar halaman aktif),
        hanya bila berbeda dari hasil OCR."""
        page = self._editor_page
        if page is None or self._loading or not self._dirty:
            return
        items = self.editor_items()
        generated = [(i.text, i.line_id) for i in self._generated_items(page)]
        if [(i.text, i.line_id) for i in items] != generated:
            page.edited = items
            self.persist()
        self._dirty = False

    @staticmethod
    def _generated_items(page: PageResult):
        saved, page.edited = page.edited, None
        try:
            return page_items(page)
        finally:
            page.edited = saved

    def persist(self) -> None:
        if self.doc and self.doc.doc_id is not None:
            self.db.update_document(self.doc)

    def save_corrections(self) -> None:
        self._dirty = True
        self.commit_editor()
        self.persist()
        self.status_label.setText("Koreksi disimpan.")

    def on_text_changed(self) -> None:
        if not self._loading:
            self._dirty = True
            self.hl_timer.start()

    def refresh_highlights(self) -> None:
        page, sels = self.page, []
        if page is not None:
            thr = self.cfg.confidence_threshold
            fmt = QTextCharFormat(); fmt.setBackground(QColor(255, 214, 0, 160))
            b = self.editor.document().begin()
            while b.isValid():
                ud = b.userData()
                line = page.line_by_id(ud.line_id) if isinstance(ud, LineData) and ud.line_id is not None else None
                if line is not None:
                    toks = list(_TOKEN.finditer(b.text()))
                    if len(toks) == len(line.words):
                        for t, w in zip(toks, line.words):
                            if w.conf < thr and t.group() == w.text:    # kata yang sudah diedit tidak di-highlight lagi
                                cur = QTextCursor(self.editor.document())
                                cur.setPosition(b.position() + t.start())
                                cur.setPosition(b.position() + t.end(), QTextCursor.KeepAnchor)
                                s = QTextEdit.ExtraSelection(); s.cursor = cur; s.format = fmt
                                sels.append(s)
                b = b.next()
        self.editor.setExtraSelections(sels)

    def _locate(self) -> tuple[Optional[int], Optional[int]]:
        """(line_id, word_index) di posisi kursor editor."""
        cur = self.editor.textCursor()
        b = cur.block()
        ud = b.userData()
        if not isinstance(ud, LineData) or ud.line_id is None:
            return None, None
        line = self.page.line_by_id(ud.line_id) if self.page else None
        if line is None:
            return None, None
        toks = list(_TOKEN.finditer(b.text()))
        if len(toks) != len(line.words):
            return ud.line_id, None
        pos = cur.positionInBlock()
        for i, t in enumerate(toks):
            if t.start() <= pos <= t.end():
                return ud.line_id, i
        return ud.line_id, None

    def on_cursor_moved(self) -> None:
        if self._loading:
            return
        lid, wi = self._locate()
        if lid is not None:
            self.view.select(lid, wi, self.page)

    def on_word_clicked(self, line_id: int, word_index: int) -> None:
        """Klik kata pada gambar -> pilih kata yang sama di editor."""
        b = self.editor.document().begin()
        while b.isValid():
            ud = b.userData()
            if isinstance(ud, LineData) and ud.line_id == line_id:
                toks = list(_TOKEN.finditer(b.text()))
                cur = QTextCursor(self.editor.document())
                if toks and word_index < len(toks):
                    t = toks[word_index]
                    cur.setPosition(b.position() + t.start())
                    cur.setPosition(b.position() + t.end(), QTextCursor.KeepAnchor)
                else:
                    cur.setPosition(b.position())
                    cur.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
                self.editor.setTextCursor(cur)
                self.editor.setFocus()
                self.editor.ensureCursorVisible()
                break
            b = b.next()
        self.view.select(line_id, word_index, self.page)

    # ===================================================================== saran ejaan
    def get_suggester(self) -> Optional[SpellSuggester]:
        if self.suggester is None:
            try:
                from ..core.engine import parse_languages
                self.suggester = SpellSuggester(parse_languages(self.cfg.languages), self.cfg.dict_path,
                                                self.cfg.confidence_threshold)
            except Exception as e:
                QMessageBox.warning(self, "Saran ejaan", f"Kamus tidak bisa dimuat: {e}")
                return None
        if not self.suggester.available:
            QMessageBox.information(self, "Saran ejaan", "Kamus belum tersedia. Jalankan:\npython -m localocr setup-models")
            return None
        self.suggester.threshold = self.cfg.confidence_threshold
        return self.suggester

    def find_suggestions(self) -> None:
        page = self.page
        sp = self.get_suggester() if page else None
        if sp is None:
            return
        self.commit_editor()
        self.suggestions = sp.suggest_page(page)
        self.refresh_suggestion_list()
        self.status_label.setText(f"{len(self.suggestions)} saran koreksi pada halaman ini.")

    def refresh_suggestion_list(self) -> None:
        self.sugg_list.clear()
        for s in self.suggestions:
            it = QListWidgetItem(f"{s.original}  →  {s.suggestion}    ({s.reason}; conf {s.conf:.0f}%)")
            it.setData(Qt.UserRole, s)
            self.sugg_list.addItem(it)

    def apply_selected_suggestion(self) -> None:
        it = self.sugg_list.currentItem()
        if not it:
            return
        self._apply(it.data(Qt.UserRole))
        self.suggestions.remove(it.data(Qt.UserRole))
        self.refresh_suggestion_list()

    def apply_all_suggestions(self) -> None:
        if self.suggestions and QMessageBox.question(
                self, "Terapkan semua", f"Terapkan {len(self.suggestions)} saran sekaligus?") == QMessageBox.Yes:
            for s in list(self.suggestions):
                self._apply(s)
            self.suggestions = []
            self.refresh_suggestion_list()

    def _apply(self, s: Suggestion) -> None:
        page = self.page
        self.commit_editor()
        if replace_word(page, s.line_id, s.word_index, s.suggestion):
            self.persist()
            self.fill_editor(page)
            self.on_word_clicked(s.line_id, s.word_index)

    def ignore_suggestion(self) -> None:
        it = self.sugg_list.currentItem()
        if it:
            self.suggestions.remove(it.data(Qt.UserRole))
            self.refresh_suggestion_list()

    # ===================================================================== riwayat
    def refresh_history(self) -> None:
        q = self.search.text().strip()
        rows = self.db.search(q) if q else self.db.list_documents()
        self.history.clear()
        for r in rows:
            it = QListWidgetItem(f"{r['name']}\n{r['created_at'][:16]} · {r['n_pages']} hal · {r['avg_conf']:.0f}%")
            it.setData(Qt.UserRole, r["id"])
            self.history.addItem(it)

    def open_history_item(self, item: QListWidgetItem) -> None:
        try:
            doc, data = self.db.get_document(item.data(Qt.UserRole))
        except (KeyError, LocalOCRError) as e:
            QMessageBox.warning(self, "Riwayat", f"Tidak bisa membuka: {e}")
            return
        self.load_document(doc, data)

    def history_menu(self, pos) -> None:
        item = self.history.itemAt(pos)
        if not item:
            return
        m = QMenu(self)
        m.addAction("Buka", lambda: self.open_history_item(item))
        m.addAction("Hapus", lambda: self.delete_history_item(item))
        m.exec(self.history.mapToGlobal(pos))

    def delete_history_item(self, item: QListWidgetItem) -> None:
        if QMessageBox.question(self, "Hapus", "Hapus dokumen ini dari riwayat?") != QMessageBox.Yes:
            return
        doc_id = item.data(Qt.UserRole)
        self.db.delete_document(doc_id)
        if self.doc and self.doc.doc_id == doc_id:
            self.doc, self.src, self.page_img = None, None, None
            self._loading = True
            self.editor.clear()
            self._loading = False
            self._editor_page, self._dirty = None, False
            self.view.set_page(None, None, 0); self.page_label.setText("  –  ")
        self.refresh_history()

    # ===================================================================== ekspor / laporan / pengaturan
    def export_dialog(self) -> None:
        if not self.doc:
            return
        self.save_corrections()
        dlg = ExportDialog(str(self.cfg.output_path), self)
        if not dlg.exec() or not dlg.formats():
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            files = export_document(self.doc, Path(dlg.folder.text()) / Path(self.doc.name).stem, dlg.formats(),
                                    self.src, self.cfg)
        except (LocalOCRError, ValueError, OSError) as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Ekspor gagal", str(e))
            return
        QApplication.restoreOverrideCursor()
        QMessageBox.information(self, "Ekspor selesai", "\n".join(str(f) for f in files))

    def raw_ocr_text(self) -> str:
        """Teks OCR murni (tanpa koreksi manual) untuk dokumen aktif."""
        saved = [p.edited for p in self.doc.pages]
        for p in self.doc.pages:
            p.edited = None
        try:
            return document_plain_text(self.doc)
        finally:
            for p, e in zip(self.doc.pages, saved):
                p.edited = e

    def accuracy_report(self) -> None:
        if not self.doc:
            return
        self.commit_editor()
        thr = self.cfg.confidence_threshold
        words = [w for p in self.doc.pages for w in p.words]
        low = sum(1 for w in words if w.conf < thr)
        lines = [f"Dokumen: {self.doc.name}", f"Engine: {self.doc.engine}  ·  bahasa: {self.doc.languages}",
                 f"Halaman: {len(self.doc.pages)}  ·  kata: {len(words)}",
                 f"Confidence rata-rata: {self.doc.mean_conf:.1f}%",
                 f"Kata di bawah {thr:.0f}% (perlu diperiksa): {low} ({100 * low / max(1, len(words)):.1f}%)", ""]
        raw, final = self.raw_ocr_text(), document_plain_text(self.doc)
        if normalize(raw) != normalize(final):
            c, w = cer(final, raw), wer(final, raw)
            lines += ["Perbandingan OCR murni vs hasil koreksi Anda (anggap koreksi = benar):",
                      f"  CER {c * 100:.2f}%  ·  WER {w * 100:.2f}%",
                      f"  Akurasi karakter {accuracy_pct(c):.2f}%  ·  akurasi kata {accuracy_pct(w):.2f}%", ""]
        else:
            lines += ["Belum ada koreksi manual, jadi akurasi sebenarnya belum bisa diukur.",
                      "Confidence adalah perkiraan engine, bukan akurasi terukur.", ""]
        box = QMessageBox(self)
        box.setWindowTitle("Laporan akurasi"); box.setText("\n".join(lines))
        ref_btn = box.addButton("Bandingkan dengan file acuan (.txt)…", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() is ref_btn:
            f, _ = QFileDialog.getOpenFileName(self, "Teks acuan (ground truth)", "", "Teks (*.txt)")
            if f:
                truth = Path(f).read_text(encoding="utf-8", errors="replace")
                c, w = cer(truth, final), wer(truth, final)
                QMessageBox.information(
                    self, "Hasil perbandingan",
                    f"Hasil saat ini vs {Path(f).name}\n\nCER {c * 100:.2f}%  ·  WER {w * 100:.2f}%\n"
                    f"Akurasi karakter {accuracy_pct(c):.2f}%\nAkurasi kata {accuracy_pct(w):.2f}%")

    def settings_dialog(self) -> None:
        try:
            langs = sorted(self.get_pipeline().engine.available_languages()) if self.get_pipeline() else []
        except LocalOCRError:
            langs = []
        dlg = SettingsDialog(self.cfg, langs, self)
        if dlg.exec():
            dlg.apply()
            self.cfg.save()
            self.pipeline = None
            self.suggester = None
            self.a_pre_on.setChecked(self.cfg.preprocess.enabled)
            self.redraw_page(); self.update_legend()
            self.status_label.setText("Pengaturan disimpan.")

    # ===================================================================== status
    def update_legend(self) -> None:
        self.legend.setText(f"<span style='background:#ffd600'>&nbsp;kuning&nbsp;</span> = confidence &lt; "
                            f"{self.cfg.confidence_threshold:.0f}% (periksa) · klik kata di gambar atau kursor di teks "
                            "untuk menyinkronkan · Ctrl+S simpan")

    def update_status(self) -> None:
        page = self.page
        if page is None:
            return
        low = sum(1 for w in page.words if w.conf < self.cfg.confidence_threshold)
        steps = ", ".join(page.preprocess_info.get("steps", [])) or "-"
        self.status_label.setText(f"Hal {page.index + 1}: sumber {page.source} · conf {page.mean_conf:.1f}% · "
                                  f"{low} kata perlu diperiksa · preprocessing: {steps}")

    def closeEvent(self, e):
        if self.worker and self.worker.isRunning():
            self.worker.cancel(); self.worker.wait(5000)
        self.commit_editor()
        self.db.close()
        super().closeEvent(e)

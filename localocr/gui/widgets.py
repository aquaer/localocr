"""Widget GUI: viewer halaman dengan kotak kata, data baris untuk editor, dan dialog."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap, QTextBlockUserData
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGraphicsRectItem, QGraphicsScene, QGraphicsView, QHBoxLayout,
                               QLabel, QLineEdit, QLineEdit as _LE, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..config import Config
from ..core.models import PageResult

YELLOW = QColor(255, 214, 0, 110)
BLUE = QColor(30, 110, 255)


def ndarray_to_qimage(img: np.ndarray) -> QImage:
    if img.ndim == 2:
        h, w = img.shape
        return QImage(np.ascontiguousarray(img).data, w, h, w, QImage.Format_Grayscale8).copy()
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    h, w = img.shape[:2]
    return QImage(np.ascontiguousarray(img).data, w, h, w * 3, QImage.Format_BGR888).copy()


class LineData(QTextBlockUserData):
    """Dilekatkan pada blok editor: id baris OCR asal (None = baris tambahan pengguna)."""

    def __init__(self, line_id: Optional[int]):
        super().__init__()
        self.line_id = line_id


class PageView(QGraphicsView):
    """Menampilkan gambar halaman + kotak kata. Kata ber-confidence rendah diberi warna kuning."""
    word_clicked = Signal(int, int)  # line_id, word_index

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QBrush(QColor(60, 60, 64)))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self._pix = None
        self._rects: list[tuple[QRectF, int, int]] = []   # (kotak, line_id, word_index)
        self._sel: list[QGraphicsRectItem] = []
        self._show_boxes = False
        self._fit = True

    # -- isi ------------------------------------------------------------------------
    def set_page(self, img: Optional[np.ndarray], page: Optional[PageResult], threshold: float,
                 show_boxes: bool = False) -> None:
        sc = self.scene()
        sc.clear()
        self._rects, self._sel = [], []
        self._show_boxes = show_boxes
        if img is None:
            self._pix = None
            return
        self._pix = sc.addPixmap(QPixmap.fromImage(ndarray_to_qimage(img)))
        self._pix.setZValue(0)
        sc.setSceneRect(self._pix.boundingRect())
        if page is not None:
            for line in page.lines:
                for wi, w in enumerate(line.words):
                    x0, y0, x1, y1 = w.bbox
                    r = QRectF(x0, y0, x1 - x0, y1 - y0)
                    self._rects.append((r, line.id, wi))
                    low = w.conf < threshold
                    if low or show_boxes:
                        item = sc.addRect(r, QPen(QColor(200, 150, 0) if low else QColor(0, 150, 80), 1.2),
                                          QBrush(YELLOW) if low else QBrush(Qt.NoBrush))
                        item.setZValue(1)
        if self._fit:
            self.fit()

    def fit(self) -> None:
        if self._pix is not None:
            self.fitInView(self._pix, Qt.KeepAspectRatio)

    def select(self, line_id: int, word_index: Optional[int], page: Optional[PageResult]) -> None:
        """Beri tanda biru pada kata (atau seluruh baris bila word_index None)."""
        sc = self.scene()
        for it in self._sel:
            sc.removeItem(it)
        self._sel = []
        if page is None or self._pix is None:
            return
        line = page.line_by_id(line_id)
        if line is None:
            return
        if word_index is not None and word_index < len(line.words):
            x0, y0, x1, y1 = line.words[word_index].bbox
        else:
            x0, y0, x1, y1 = line.bbox
        item = sc.addRect(QRectF(x0 - 2, y0 - 2, x1 - x0 + 4, y1 - y0 + 4), QPen(BLUE, 2.5), QBrush(QColor(30, 110, 255, 40)))
        item.setZValue(2)
        self._sel.append(item)
        self.ensureVisible(item, 60, 60)

    # -- interaksi --------------------------------------------------------------------
    def wheelEvent(self, e):
        if e.modifiers() & Qt.ControlModifier:
            self._fit = False
            f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
            self.scale(f, f)
        else:
            super().wheelEvent(e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._fit:
            self.fit()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._rects:
            p: QPointF = self.mapToScene(e.position().toPoint())
            hits = [(r.width() * r.height(), lid, wi) for r, lid, wi in self._rects if r.contains(p)]
            if hits:
                _, lid, wi = min(hits)
                self.word_clicked.emit(lid, wi)
        super().mousePressEvent(e)


class SettingsDialog(QDialog):
    def __init__(self, cfg: Config, available_langs: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pengaturan")
        self.cfg = cfg
        f = QFormLayout(self)
        self.engine = QComboBox(); self.engine.addItems(["tesseract", "paddle"]); self.engine.setCurrentText(cfg.engine)
        self.lang = QLineEdit(cfg.languages)
        self.lang.setToolTip("Kode Tesseract digabung '+', mis. ind+eng. Tersedia: " + (", ".join(available_langs) or "-"))
        self.thr = QDoubleSpinBox(); self.thr.setRange(0, 100); self.thr.setSuffix(" %"); self.thr.setValue(cfg.confidence_threshold)
        self.gpu = QCheckBox("Gunakan GPU (hanya PaddleOCR)"); self.gpu.setChecked(cfg.use_gpu)
        self.pdf_dpi = QSpinBox(); self.pdf_dpi.setRange(100, 600); self.pdf_dpi.setValue(cfg.pdf_dpi)
        import os
        self.workers = QSpinBox(); self.workers.setRange(1, max(1, os.cpu_count() or 1)); self.workers.setValue(cfg.workers)
        self.workers.setToolTip("Jumlah file yang diproses bersamaan pada batch. Lebih banyak = lebih cepat tetapi memakai lebih banyak RAM/CPU.")
        self.textlayer = QCheckBox("Pakai teks asli PDF bila ada"); self.textlayer.setChecked(cfg.prefer_pdf_text_layer)
        self.tables = QCheckBox("Deteksi tabel bergaris"); self.tables.setChecked(cfg.detect_tables)
        p = cfg.preprocess
        self.pre = QCheckBox("Preprocessing aktif"); self.pre.setChecked(p.enabled)
        self.deskew = QCheckBox("Deskew"); self.deskew.setChecked(p.deskew)
        self.persp = QCheckBox("Koreksi perspektif"); self.persp.setChecked(p.perspective)
        self.upscale = QCheckBox("Upscale otomatis"); self.upscale.setChecked(p.upscale)
        self.shadow = QCheckBox("Hapus bayangan"); self.shadow.setChecked(p.remove_shadow)
        self.denoise = QCheckBox("Denoise"); self.denoise.setChecked(p.denoise)
        self.binarize = QComboBox(); self.binarize.addItems(["none", "otsu", "sauvola", "adaptive"]); self.binarize.setCurrentText(p.binarize)
        self.data_dir = QLineEdit(cfg.data_dir)
        b = QPushButton("Pilih…"); b.clicked.connect(self._pick)
        row = QHBoxLayout(); row.addWidget(self.data_dir); row.addWidget(b)
        f.addRow("Engine OCR", self.engine); f.addRow("Bahasa OCR", self.lang)
        f.addRow("Ambang confidence", self.thr); f.addRow("", self.gpu); f.addRow("DPI render PDF", self.pdf_dpi); f.addRow("File paralel (batch)", self.workers)
        f.addRow("", self.textlayer); f.addRow("", self.tables)
        f.addRow("", self.pre); f.addRow("", self.deskew); f.addRow("", self.persp); f.addRow("", self.upscale)
        f.addRow("", self.shadow); f.addRow("", self.denoise); f.addRow("Binarisasi", self.binarize)
        f.addRow("Folder data (berlaku saat aplikasi dibuka ulang)", row)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _pick(self):
        d = QFileDialog.getExistingDirectory(self, "Folder data", self.data_dir.text())
        if d:
            self.data_dir.setText(d)

    def apply(self) -> None:
        c, p = self.cfg, self.cfg.preprocess
        c.engine = self.engine.currentText(); c.languages = self.lang.text().strip() or c.languages
        c.confidence_threshold = self.thr.value(); c.use_gpu = self.gpu.isChecked(); c.pdf_dpi = self.pdf_dpi.value(); c.workers = self.workers.value()
        c.prefer_pdf_text_layer = self.textlayer.isChecked(); c.detect_tables = self.tables.isChecked()
        p.enabled = self.pre.isChecked(); p.deskew = self.deskew.isChecked(); p.perspective = self.persp.isChecked()
        p.upscale = self.upscale.isChecked(); p.remove_shadow = self.shadow.isChecked(); p.denoise = self.denoise.isChecked()
        p.binarize = self.binarize.currentText(); c.data_dir = self.data_dir.text().strip() or c.data_dir


class ExportDialog(QDialog):
    def __init__(self, default_dir: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Ekspor")
        lay = QVBoxLayout(self)
        self.boxes = {f: QCheckBox(label) for f, label in
                      [("txt", "Teks (.txt)"), ("docx", "Word (.docx)"), ("json", "JSON dengan bbox & confidence (.json)"),
                       ("pdf", "PDF searchable (.pdf)")]}
        for f, b in self.boxes.items():
            b.setChecked(f in ("txt", "pdf"))
            lay.addWidget(b)
        self.folder = _LE(default_dir)
        row = QHBoxLayout(); row.addWidget(self.folder)
        pick = QPushButton("Pilih…"); pick.clicked.connect(self._pick); row.addWidget(pick)
        lay.addWidget(QLabel("Folder tujuan:")); lay.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); lay.addWidget(bb)

    def _pick(self):
        d = QFileDialog.getExistingDirectory(self, "Folder tujuan", self.folder.text())
        if d:
            self.folder.setText(d)

    def formats(self) -> list[str]:
        return [f for f, b in self.boxes.items() if b.isChecked()]


class PasswordDialog(QDialog):
    def __init__(self, creating: bool, parent=None, message: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Riwayat OCR")
        lay = QVBoxLayout(self)
        if creating:
            lay.addWidget(QLabel("Database riwayat baru. Enkripsi dengan password?\n"
                                 "(Kosongkan untuk tanpa enkripsi. Password tidak bisa dipulihkan!)"))
        else:
            lay.addWidget(QLabel(message or "Database terenkripsi. Masukkan password:"))
        self.pw = QLineEdit(); self.pw.setEchoMode(QLineEdit.Password); lay.addWidget(self.pw)
        self.pw2: Optional[QLineEdit] = None
        if creating:
            self.pw2 = QLineEdit(); self.pw2.setEchoMode(QLineEdit.Password); self.pw2.setPlaceholderText("Ulangi password")
            lay.addWidget(self.pw2)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok); bb.rejected.connect(self.reject); lay.addWidget(bb)

    def _ok(self):
        if self.pw2 is not None and self.pw.text() != self.pw2.text():
            self.pw2.clear(); self.pw2.setPlaceholderText("Password tidak sama, ulangi")
            return
        self.accept()

    def password(self) -> Optional[str]:
        return self.pw.text() or None

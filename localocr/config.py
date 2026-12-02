"""Konfigurasi aplikasi. Disimpan sebagai JSON di folder aplikasi (config.json)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


def app_root() -> Path:
    """Folder induk aplikasi (bisa diganti dengan variabel env LOCALOCR_HOME)."""
    env = os.environ.get("LOCALOCR_HOME")
    return Path(env).resolve() if env else Path(__file__).resolve().parent.parent


@dataclass
class PreprocessConfig:
    enabled: bool = True
    grayscale: bool = True
    remove_shadow: bool = True
    contrast: bool = True
    denoise: bool = True
    # none | otsu | sauvola | adaptive. "none" biasanya terbaik untuk engine LSTM
    # (Tesseract melakukan binarisasi internalnya sendiri); diuji lewat evaluate.py.
    binarize: str = "none"
    deskew: bool = True
    perspective: bool = True
    upscale: bool = True
    target_dpi: int = 300
    max_upscale: float = 3.0


@dataclass
class Config:
    engine: str = "tesseract"          # tesseract | paddle
    languages: str = "ind+eng"         # kode Tesseract digabung dengan '+'
    confidence_threshold: float = 90.0  # kata di bawah ini di-highlight kuning
    use_gpu: bool = False               # hanya berpengaruh untuk PaddleOCR
    psm: int = 3                        # page segmentation mode Tesseract (3 = otomatis, multi-kolom)
    pdf_dpi: int = 300
    prefer_pdf_text_layer: bool = True  # pakai teks asli PDF bila ada
    detect_tables: bool = True
    max_megapixels: float = 150.0
    workers: int = 1                    # jumlah file diproses paralel pada batch
    data_dir: str = "data"              # database + hasil ekspor
    models_dir: str = "models"
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)

    # ---- path helper -------------------------------------------------
    def _abs(self, p: str) -> Path:
        path = Path(p).expanduser()
        return path if path.is_absolute() else app_root() / path

    @property
    def data_path(self) -> Path:
        return self._abs(self.data_dir)

    @property
    def models_path(self) -> Path:
        return self._abs(self.models_dir)

    @property
    def tessdata_path(self) -> Path:
        return self.models_path / "tessdata"

    @property
    def dict_path(self) -> Path:
        return self.models_path / "dict"

    @property
    def db_path(self) -> Path:
        return self.data_path / "localocr.db"

    @property
    def output_path(self) -> Path:
        return self.data_path / "output"

    # ---- persistence -------------------------------------------------
    @staticmethod
    def default_file() -> Path:
        return app_root() / "config.json"

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        path = path or cls.default_file()
        cfg = cls()
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return cfg
            pre = raw.pop("preprocess", {})
            known = {f.name for f in fields(cls)}
            for k, v in raw.items():
                if k in known and k != "preprocess":
                    setattr(cfg, k, v)
            pknown = {f.name for f in fields(PreprocessConfig)}
            for k, v in pre.items():
                if k in pknown:
                    setattr(cfg.preprocess, k, v)
        return cfg

    def save(self, path: Path | None = None) -> None:
        path = path or self.default_file()
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

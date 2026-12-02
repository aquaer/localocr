"""Adapter engine OCR. Engine bisa diganti lewat Config.engine ("tesseract" | "paddle")."""
from __future__ import annotations

import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..config import Config
from ..errors import EngineUnavailableError, UnsupportedLanguageError
from .models import BBox

log = logging.getLogger("localocr.engine")


@dataclass
class RawWord:
    text: str
    conf: float
    bbox: BBox
    block: int = 0
    par: int = 0
    line: int = 0


class OCREngine(ABC):
    name = "base"
    provides_layout = True  # True bila block/par/line berasal dari engine

    @abstractmethod
    def available_languages(self) -> set[str]: ...

    @abstractmethod
    def recognize(self, image: np.ndarray, languages: Sequence[str]) -> list[RawWord]: ...

    def check_languages(self, languages: Sequence[str]) -> None:
        have = self.available_languages()
        missing = [l for l in languages if l not in have]
        if missing:
            raise UnsupportedLanguageError(
                f"Bahasa tidak tersedia: {', '.join(missing)}. Tersedia: {', '.join(sorted(have)) or '(kosong)'}. "
                "Jalankan `python -m localocr setup-models` untuk menyiapkan model.")


class TesseractEngine(OCREngine):
    name = "tesseract"

    def __init__(self, cfg: Config):
        try:
            import pytesseract
        except ImportError as e:  # pragma: no cover
            raise EngineUnavailableError("Paket 'pytesseract' belum terpasang.") from e
        self._pt = pytesseract
        self.psm = cfg.psm
        tessdata = cfg.tessdata_path
        if tessdata.is_dir() and any(tessdata.glob("*.traineddata")):
            os.environ["TESSDATA_PREFIX"] = str(tessdata)  # model lokal di ./models
        try:
            self._pt.get_tesseract_version()
        except Exception as e:
            raise EngineUnavailableError(
                "Program Tesseract tidak ditemukan di PATH. Pasang Tesseract 5 "
                "(lihat README bagian Instalasi) lalu coba lagi.") from e
        self._langs: set[str] | None = None

    def available_languages(self) -> set[str]:
        if self._langs is None:
            try:
                self._langs = {l for l in self._pt.get_languages(config="") if l != "osd"}
            except Exception as e:
                raise EngineUnavailableError(f"Gagal membaca daftar bahasa Tesseract: {e}") from e
        return self._langs

    def recognize(self, image: np.ndarray, languages: Sequence[str]) -> list[RawWord]:
        self.check_languages(languages)
        config = f"--oem 1 --psm {self.psm} --dpi 300 -c preserve_interword_spaces=1"
        d = self._pt.image_to_data(image, lang="+".join(languages), config=config,
                                   output_type=self._pt.Output.DICT)
        words: list[RawWord] = []
        for i, level in enumerate(d["level"]):
            if level != 5:
                continue
            text = (d["text"][i] or "").strip()
            if not text:
                continue
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            conf = max(0.0, float(d["conf"][i]))
            words.append(RawWord(text, conf, (x, y, x + w, y + h),
                                 d["block_num"][i], d["par_num"][i], d["line_num"][i]))
        return words


class PaddleEngine(OCREngine):
    """Adapter PaddleOCR (opsional). Model harus sudah ada di ./models/paddle agar berjalan offline.

    CATATAN: adapter ini belum diuji pada lingkungan pengembangan (paket paddle tidak terpasang).
    """
    name = "paddle"
    provides_layout = False
    _LANGMAP = {"eng": "en", "ind": "latin", "msa": "latin"}

    def __init__(self, cfg: Config):
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except ImportError as e:
            raise EngineUnavailableError(
                "PaddleOCR belum terpasang. `pip install paddleocr paddlepaddle` lalu "
                "letakkan model di ./models/paddle, atau gunakan engine 'tesseract'.") from e
        self._cls = PaddleOCR
        self._cfg = cfg
        self._inst: dict[str, object] = {}

    def available_languages(self) -> set[str]:
        return set(self._LANGMAP)

    def _get(self, lang: str):
        if lang not in self._inst:
            kw = dict(lang=lang, use_gpu=self._cfg.use_gpu, show_log=False)
            base = self._cfg.models_path / "paddle" / lang
            if base.is_dir():
                kw.update(det_model_dir=str(base / "det"), rec_model_dir=str(base / "rec"),
                          cls_model_dir=str(base / "cls"))
            self._inst[lang] = self._cls(**kw)
        return self._inst[lang]

    def recognize(self, image: np.ndarray, languages: Sequence[str]) -> list[RawWord]:
        self.check_languages(languages)
        lang = "latin" if any(self._LANGMAP[l] == "latin" for l in languages) else "en"
        res = self._get(lang).ocr(image, cls=True)
        out: list[RawWord] = []
        for li, item in enumerate(res[0] or []):
            poly, (text, conf) = item
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            x0, y0, x1, y1 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            toks = text.split()
            if not toks:
                continue
            total = sum(len(t) for t in toks) + (len(toks) - 1)
            cx = x0
            for t in toks:  # bagi lebar kotak baris secara proporsional per kata
                wpx = (x1 - x0) * len(t) / total
                out.append(RawWord(t, float(conf) * 100.0, (int(cx), y0, int(cx + wpx), y1), 0, li, li))
                cx += wpx + (x1 - x0) / total
        return out


def make_engine(cfg: Config) -> OCREngine:
    name = cfg.engine.lower()
    if name == "tesseract":
        return TesseractEngine(cfg)
    if name == "paddle":
        return PaddleEngine(cfg)
    raise EngineUnavailableError(f"Engine tidak dikenal: '{cfg.engine}' (pilih: tesseract, paddle)")


def parse_languages(spec: str) -> list[str]:
    langs = [l for l in re.split(r"[+,\s]+", spec.strip()) if l]
    if not langs:
        raise UnsupportedLanguageError("Bahasa OCR belum dipilih.")
    return langs

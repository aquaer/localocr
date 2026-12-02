"""Struktur data hasil OCR. Semua koordinat dalam piksel gambar ASLI halaman."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

BBox = tuple[int, int, int, int]  # x0, y0, x1, y1


def union_bbox(boxes: list[BBox]) -> BBox:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


@dataclass
class Word:
    text: str
    conf: float          # 0..100
    bbox: BBox

    def to_dict(self) -> dict:
        return {"text": self.text, "conf": round(self.conf, 2), "bbox": list(self.bbox)}

    @classmethod
    def from_dict(cls, d: dict) -> "Word":
        return cls(d["text"], d["conf"], tuple(d["bbox"]))  # type: ignore[arg-type]


@dataclass
class Line:
    words: list[Word]
    id: int = 0          # indeks unik dalam halaman, urutan baca

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def bbox(self) -> BBox:
        return union_bbox([w.bbox for w in self.words])

    @property
    def conf(self) -> float:
        return sum(w.conf for w in self.words) / len(self.words) if self.words else 0.0

    def to_dict(self) -> dict:
        return {"id": self.id, "words": [w.to_dict() for w in self.words]}

    @classmethod
    def from_dict(cls, d: dict) -> "Line":
        return cls([Word.from_dict(w) for w in d["words"]], d.get("id", 0))


@dataclass
class Paragraph:
    lines: list[Line]

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines)

    def to_dict(self) -> dict:
        return {"lines": [l.to_dict() for l in self.lines]}

    @classmethod
    def from_dict(cls, d: dict) -> "Paragraph":
        return cls([Line.from_dict(l) for l in d["lines"]])


@dataclass
class Cell:
    row: int
    col: int
    bbox: BBox
    text: str = ""
    conf: float = 100.0

    def to_dict(self) -> dict:
        return {"row": self.row, "col": self.col, "bbox": list(self.bbox),
                "text": self.text, "conf": round(self.conf, 2)}

    @classmethod
    def from_dict(cls, d: dict) -> "Cell":
        return cls(d["row"], d["col"], tuple(d["bbox"]), d["text"], d.get("conf", 100.0))  # type: ignore[arg-type]


@dataclass
class Table:
    bbox: BBox
    n_rows: int
    n_cols: int
    cells: list[Cell]

    def grid(self) -> list[list[str]]:
        g = [["" for _ in range(self.n_cols)] for _ in range(self.n_rows)]
        for c in self.cells:
            g[c.row][c.col] = c.text
        return g

    def to_dict(self) -> dict:
        return {"bbox": list(self.bbox), "n_rows": self.n_rows, "n_cols": self.n_cols,
                "cells": [c.to_dict() for c in self.cells]}

    @classmethod
    def from_dict(cls, d: dict) -> "Table":
        return cls(tuple(d["bbox"]), d["n_rows"], d["n_cols"],  # type: ignore[arg-type]
                   [Cell.from_dict(c) for c in d["cells"]])


@dataclass
class EditedItem:
    """Satu baris hasil edit pengguna. line_id None = baris tambahan/pemisah paragraf."""
    text: str
    line_id: Optional[int] = None   # None dan text=="" -> pemisah paragraf

    def to_dict(self) -> dict:
        return {"text": self.text, "line_id": self.line_id}

    @classmethod
    def from_dict(cls, d: dict) -> "EditedItem":
        return cls(d["text"], d.get("line_id"))


@dataclass
class PageResult:
    index: int
    width: int
    height: int
    paragraphs: list[Paragraph] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    source: str = "ocr"                      # "ocr" | "text-layer"
    preprocess_info: dict = field(default_factory=dict)
    edited: Optional[list[EditedItem]] = None  # hasil koreksi manual (urutan baris)

    # ---- akses ----------------------------------------------------------
    @property
    def lines(self) -> list[Line]:
        return [l for p in self.paragraphs for l in p.lines]

    @property
    def words(self) -> list[Word]:
        return [w for l in self.lines for w in l.words]

    @property
    def mean_conf(self) -> float:
        ws = self.words
        return sum(w.conf for w in ws) / len(ws) if ws else 0.0

    def line_by_id(self, line_id: int) -> Optional[Line]:
        for l in self.lines:
            if l.id == line_id:
                return l
        return None

    def assign_line_ids(self) -> None:
        for i, l in enumerate(self.lines):
            l.id = i

    def to_dict(self) -> dict:
        return {
            "index": self.index, "width": self.width, "height": self.height,
            "source": self.source, "preprocess_info": self.preprocess_info,
            "paragraphs": [p.to_dict() for p in self.paragraphs],
            "tables": [t.to_dict() for t in self.tables],
            "edited": None if self.edited is None else [e.to_dict() for e in self.edited],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PageResult":
        return cls(
            index=d["index"], width=d["width"], height=d["height"],
            paragraphs=[Paragraph.from_dict(p) for p in d["paragraphs"]],
            tables=[Table.from_dict(t) for t in d.get("tables", [])],
            source=d.get("source", "ocr"), preprocess_info=d.get("preprocess_info", {}),
            edited=None if d.get("edited") is None else [EditedItem.from_dict(e) for e in d["edited"]],
        )


@dataclass
class DocumentResult:
    name: str
    engine: str
    languages: str
    pages: list[PageResult] = field(default_factory=list)
    doc_id: Optional[int] = None

    @property
    def mean_conf(self) -> float:
        ws = [w for p in self.pages for w in p.words]
        return sum(w.conf for w in ws) / len(ws) if ws else 0.0

    def to_dict(self) -> dict:
        return {"name": self.name, "engine": self.engine, "languages": self.languages,
                "pages": [p.to_dict() for p in self.pages]}

    @classmethod
    def from_dict(cls, d: dict, doc_id: Optional[int] = None) -> "DocumentResult":
        return cls(d["name"], d["engine"], d["languages"],
                   [PageResult.from_dict(p) for p in d["pages"]], doc_id)

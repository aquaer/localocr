"""Logika umum ekspor: urutan baris akhir (setelah koreksi manual), paragraf, dan tabel."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..core.models import DocumentResult, EditedItem, Line, PageResult, Table


@dataclass
class FlowItem:
    """Elemen aliran halaman: paragraf (daftar baris teks) atau tabel."""
    kind: str                       # "paragraph" | "table"
    lines: Optional[list[str]] = None
    table: Optional[Table] = None


def _in_table(line: Line, tables: list[Table]) -> Optional[Table]:
    x0, y0, x1, y1 = line.bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for t in tables:
        tx0, ty0, tx1, ty1 = t.bbox
        if tx0 <= cx <= tx1 and ty0 <= cy <= ty1:
            return t
    return None


def page_items(page: PageResult) -> list[EditedItem]:
    """Urutan baris halaman: hasil edit pengguna bila ada, kalau tidak dari hasil OCR.
    Pemisah paragraf = EditedItem(text="", line_id=None)."""
    if page.edited is not None:
        return page.edited
    items: list[EditedItem] = []
    for pi, p in enumerate(page.paragraphs):
        if pi:
            items.append(EditedItem("", None))
        for l in p.lines:
            items.append(EditedItem(l.text, l.id))
    return items


def page_flow(page: PageResult) -> list[FlowItem]:
    """Aliran halaman: paragraf dan tabel. Baris yang berada di dalam tabel diganti tabelnya."""
    flow: list[FlowItem] = []
    cur: list[str] = []
    emitted: set[int] = set()

    def flush() -> None:
        nonlocal cur
        if cur:
            flow.append(FlowItem("paragraph", lines=cur))
            cur = []

    for it in page_items(page):
        if not it.text.strip() and it.line_id is None:
            flush()
            continue
        line = page.line_by_id(it.line_id) if it.line_id is not None else None
        tbl = _in_table(line, page.tables) if line is not None else None
        if tbl is not None:
            flush()
            if id(tbl) not in emitted:
                emitted.add(id(tbl))
                flow.append(FlowItem("table", table=tbl))
            continue
        cur.append(it.text)
    flush()
    return flow


def page_plain_text(page: PageResult) -> str:
    parts = []
    for item in page_flow(page):
        if item.kind == "paragraph":
            parts.append("\n".join(item.lines))
        else:
            parts.append("\n".join("\t".join(r) for r in item.table.grid()))
    return "\n\n".join(parts)


def document_plain_text(doc: DocumentResult) -> str:
    return "\n\n".join(page_plain_text(p) for p in doc.pages)


def overlay_words(page: PageResult):
    """(teks, bbox) untuk lapisan teks tak terlihat pada PDF searchable; memakai koreksi manual bila ada."""
    out = []
    if page.edited is None:
        return [(w.text, w.bbox) for w in page.words]
    for it in page.edited:
        if it.line_id is None:
            continue
        line = page.line_by_id(it.line_id)
        if line is None or not it.text.strip():
            continue
        toks = it.text.split()
        if len(toks) == len(line.words):
            out.extend((t, w.bbox) for t, w in zip(toks, line.words))
        else:
            out.append((it.text, line.bbox))
    return out

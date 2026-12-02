"""Operasi koreksi manual pada PageResult (dipakai GUI dan saran ejaan)."""
from __future__ import annotations

from .models import EditedItem, PageResult
from ..export.common import page_items


def ensure_edited(page: PageResult) -> list[EditedItem]:
    if page.edited is None:
        page.edited = [EditedItem(i.text, i.line_id) for i in page_items(page)]
    return page.edited


def replace_word(page: PageResult, line_id: int, word_index: int, new_text: str) -> bool:
    """Ganti kata ke-``word_index`` (berdasar pemisahan spasi) pada baris ``line_id``."""
    items = ensure_edited(page)
    for it in items:
        if it.line_id == line_id:
            toks = it.text.split()
            if word_index >= len(toks):
                return False
            toks[word_index] = new_text
            it.text = " ".join(toks)
            return True
    return False

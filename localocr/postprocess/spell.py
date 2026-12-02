"""Saran koreksi ejaan OFFLINE untuk hasil OCR.

Hanya MENYARANKAN; tidak pernah mengubah teks sendiri (pengguna menyetujui di GUI atau lewat
``core.edit.replace_word``). Strategi (paling konservatif dulu):
  1. kata sudah ada di kamus -> tidak disentuh, berapa pun confidence-nya;
  2. kesalahan baca umum (0/O, 1/l/I, 5/S, rn/m, vv/w, cl/d ...) yang menghasilkan kata kamus;
  3. SymSpell (jarak edit <= 2) hanya untuk kata ber-confidence rendah.
Kamus: Inggris (bawaan symspellpy) + Indonesia (models/dict/id_50k.txt, daftar frekuensi kata).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..core.models import PageResult

log = logging.getLogger("localocr.spell")

_CORE = re.compile(r"^([^\w]*)(\w[\w'’\-.,]*?)([^\w]*)$", re.UNICODE)

# kesalahan baca yang lazim: (yang salah terbaca -> kemungkinan benar)
_CHAR_SWAPS = [("0", "o"), ("1", "l"), ("1", "i"), ("5", "s"), ("8", "b"), ("6", "g"), ("4", "a"), ("2", "z"),
               ("rn", "m"), ("vv", "w"), ("cl", "d"), ("ii", "u"), ("|", "l"), ("l", "i"), ("i", "l"), ("I", "l")]
_TO_DIGIT = {"O": "0", "o": "0", "l": "1", "I": "1", "i": "1", "S": "5", "s": "5", "B": "8", "Z": "2"}


@dataclass
class Suggestion:
    page: int
    line_id: int
    word_index: int
    original: str
    suggestion: str
    reason: str
    conf: float


def _find_en_dictionary() -> Optional[Path]:
    try:
        import symspellpy
        p = Path(symspellpy.__file__).parent / "frequency_dictionary_en_82_765.txt"
        return p if p.exists() else None
    except ImportError:
        return None


def _match_case(src: str, cand: str) -> str:
    if src.isupper() and len(src) > 1:
        return cand.upper()
    if src[:1].isupper():
        return cand[:1].upper() + cand[1:]
    return cand


class SpellSuggester:
    def __init__(self, languages: list[str], dict_dir: Path, threshold: float = 90.0):
        from symspellpy import SymSpell
        self.threshold = threshold
        self.sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        loaded = []
        if "eng" in languages:
            p = _find_en_dictionary()
            if p and self.sym.load_dictionary(str(p), 0, 1):
                loaded.append("eng")
        if "ind" in languages:
            p = Path(dict_dir) / "id_50k.txt"
            if p.exists() and self.sym.load_dictionary(str(p), 0, 1, separator=" "):
                loaded.append("ind")
            else:
                log.warning("Kamus Indonesia tidak ditemukan (%s); jalankan `setup-models`.", p)
        self.loaded = loaded
        self.words = self.sym.words  # dict kata -> frekuensi

    @property
    def available(self) -> bool:
        return bool(self.loaded)

    def _known(self, w: str) -> bool:
        return w.lower() in self.words

    # ------------------------------------------------------------------
    def suggest_token(self, token: str, conf: float) -> Optional[tuple[str, str]]:
        """Kembalikan (kata_usulan_utuh_dgn_tanda_baca, alasan) atau None."""
        m = _CORE.match(token)
        if not m:
            return None
        pre, core, post = m.groups()
        if len(core) < 2:
            return None
        letters = sum(ch.isalpha() for ch in core)
        digits = sum(ch.isdigit() for ch in core)

        # (a) angka yang berisi huruf mirip angka: "2O23" -> "2023"
        has_sep = any(c in ".," for c in core)
        if digits >= 1 and (digits >= letters or has_sep) and all(c.isdigit() or c in _TO_DIGIT or c in ".," for c in core):
            fixed = "".join(_TO_DIGIT.get(c, c) for c in core)
            if fixed != core:
                return pre + fixed + post, "huruf yang mirip angka di dalam bilangan"
            return None
        if not any(ch.isalpha() for ch in core) or core.isdigit():
            return None
        if len(core) <= 4 and core.isupper():
            return None  # singkatan
        if self._known(core.replace("’", "'")):
            return None

        low = conf < self.threshold
        mixed = digits > 0 and letters > 0
        if not (low or mixed):
            return None

        # (b) kesalahan baca umum. Deterministik: perubahan paling sedikit dulu, lalu kata paling sering dipakai.
        for bad, good in _CHAR_SWAPS:
            if bad in core:
                best = self._best_candidate(core, bad, good)
                if best:
                    return pre + _match_case(core, best) + post, f"kemungkinan salah baca '{bad}' → '{good}'"

        # (c) SymSpell untuk confidence rendah
        if low and core.isalpha() and len(core) >= 4:
            from symspellpy import Verbosity
            dist = 1 if len(core) <= 5 else 2
            res = self.sym.lookup(core.lower(), Verbosity.TOP, max_edit_distance=dist, ignore_token=r"\d")
            if res and res[0].term != core.lower():
                return pre + _match_case(core, res[0].term) + post, f"kata terdekat di kamus (jarak {res[0].distance})"
        return None

    def _best_candidate(self, core: str, bad: str, good: str) -> Optional[str]:
        """Kandidat kata-kamus dari mengganti ``bad``->``good``; terurut (jumlah perubahan, -frekuensi, teks)."""
        cands: dict[str, int] = {}
        for c in _single_replacements(core, bad, good):          # 1 perubahan
            cands.setdefault(c, 1)
        cands.setdefault(core.replace(bad, good), core.count(bad))  # semua kemunculan sekaligus
        known = [(n, -self.words[c.lower()], c) for c, n in cands.items() if c != core and self._known(c)]
        return min(known)[2] if known else None

    def suggest_page(self, page: PageResult) -> list[Suggestion]:
        out: list[Suggestion] = []
        for line in page.lines:
            # saran hanya untuk teks OCR asli; baris yang sudah diedit pengguna dilewati
            if page.edited is not None and any(e.line_id == line.id and e.text != line.text for e in page.edited):
                continue
            for wi, w in enumerate(line.words):
                r = self.suggest_token(w.text, w.conf)
                if r:
                    out.append(Suggestion(page.index, line.id, wi, w.text, r[0], r[1], w.conf))
        return out


def _single_replacements(core: str, bad: str, good: str):
    """Ganti kemunculan ``bad`` satu per satu (bukan semuanya sekaligus)."""
    i = core.find(bad)
    while i != -1:
        yield core[:i] + good + core[i + len(bad):]
        i = core.find(bad, i + 1)

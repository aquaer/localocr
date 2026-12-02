"""Riwayat hasil OCR di SQLite lokal (FTS5 untuk pencarian teks penuh), enkripsi opsional.

Enkripsi: Fernet (AES-128-CBC + HMAC) dengan kunci dari password via scrypt. Bila enkripsi aktif,
nama dokumen, teks, hasil OCR (JSON) dan file sumber dienkripsi; indeks FTS tidak dibuat (agar teks
tidak bocor lewat indeks) dan pencarian dilakukan setelah dekripsi di memori. Kolom waktu, jumlah
halaman, rata-rata confidence, engine & bahasa tetap plaintext.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import sqlite3
import zlib
from datetime import datetime
from pathlib import Path
from typing import Optional

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from ..core.models import DocumentResult
from ..errors import LocalOCRError, WrongPasswordError
from ..export.common import document_plain_text

log = logging.getLogger("localocr.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name BLOB NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    engine TEXT, languages TEXT,
    n_pages INTEGER, avg_conf REAL,
    text BLOB, result BLOB NOT NULL, source BLOB, source_ext TEXT
);
"""
_VERIFY = b"localocr-ok"


class Database:
    def __init__(self, path: Path, password: Optional[str] = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existed = self.path.exists()
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self._fernet: Optional[Fernet] = None
        self.fts = self._init_fts()
        enc = self._meta("encrypted")
        if enc is None:  # database baru
            if password:
                salt = base64.b64encode(_urandom(16)).decode()
                self._set_meta("salt", salt)
                self._fernet = self._derive(password, salt)
                self._set_meta("verify", self._fernet.encrypt(_VERIFY).decode())
                self._set_meta("encrypted", "1")
            else:
                self._set_meta("encrypted", "0")
        elif enc == "1":
            if not password:
                raise WrongPasswordError("Database ini terenkripsi; password diperlukan.")
            f = self._derive(password, self._meta("salt") or "")
            try:
                if f.decrypt((self._meta("verify") or "").encode()) != _VERIFY:
                    raise InvalidToken
            except InvalidToken:
                raise WrongPasswordError("Password database salah.") from None
            self._fernet = f
        elif password:
            log.warning("Database %s tidak terenkripsi; password diabaikan.", self.path.name)
        self.conn.commit()
        log.info("Database dibuka: %s (terenkripsi=%s, fts=%s)", self.path, self.encrypted, self.fts)

    # -- kunci ------------------------------------------------------------------
    @staticmethod
    def _derive(password: str, salt_b64: str) -> Fernet:
        kdf = Scrypt(salt=base64.b64decode(salt_b64), length=32, n=2 ** 15, r=8, p=1)
        return Fernet(base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8"))))

    @property
    def encrypted(self) -> bool:
        return self._fernet is not None

    def _enc(self, data: bytes) -> bytes:
        return self._fernet.encrypt(data) if self._fernet else data

    def _dec(self, data: bytes) -> bytes:
        if not self._fernet:
            return data
        try:
            return self._fernet.decrypt(data)
        except InvalidToken as e:
            raise LocalOCRError("Data di database rusak atau kunci tidak cocok.") from e

    # -- meta / fts -------------------------------------------------------------------
    def _meta(self, key: str) -> Optional[str]:
        r = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else None

    def _set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES (?,?)", (key, value))

    def _init_fts(self) -> bool:
        try:
            self.conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(name, text, tokenize='unicode61')")
            return True
        except sqlite3.OperationalError:
            log.warning("SQLite tanpa FTS5; pencarian memakai LIKE.")
            return False

    # -- CRUD --------------------------------------------------------------------------------
    def _pack(self, doc: DocumentResult) -> bytes:
        return self._enc(zlib.compress(json.dumps(doc.to_dict(), ensure_ascii=False).encode("utf-8")))

    def add_document(self, doc: DocumentResult, source_bytes: Optional[bytes] = None) -> int:
        text = document_plain_text(doc)
        now = datetime.now().isoformat(timespec="seconds")
        cur = self.conn.execute(
            "INSERT INTO documents(name,created_at,updated_at,engine,languages,n_pages,avg_conf,text,result,source,source_ext)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (self._enc(doc.name.encode("utf-8")), now, now, doc.engine, doc.languages, len(doc.pages),
             doc.mean_conf, self._enc(text.encode("utf-8")), self._pack(doc),
             self._enc(source_bytes) if source_bytes else None, Path(doc.name).suffix.lower()))
        doc_id = cur.lastrowid
        if self.fts and not self.encrypted:
            self.conn.execute("INSERT INTO docs_fts(rowid,name,text) VALUES (?,?,?)", (doc_id, doc.name, text))
        self.conn.commit()
        doc.doc_id = doc_id
        return doc_id

    def update_document(self, doc: DocumentResult) -> None:
        """Simpan ulang hasil (mis. setelah koreksi manual)."""
        if doc.doc_id is None:
            raise ValueError("Dokumen belum tersimpan.")
        text = document_plain_text(doc)
        self.conn.execute("UPDATE documents SET result=?, text=?, avg_conf=?, updated_at=? WHERE id=?",
                          (self._pack(doc), self._enc(text.encode("utf-8")), doc.mean_conf,
                           datetime.now().isoformat(timespec="seconds"), doc.doc_id))
        if self.fts and not self.encrypted:
            self.conn.execute("UPDATE docs_fts SET text=? WHERE rowid=?", (text, doc.doc_id))
        self.conn.commit()

    def get_document(self, doc_id: int) -> tuple[DocumentResult, Optional[bytes]]:
        r = self.conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        if r is None:
            raise KeyError(doc_id)
        data = json.loads(zlib.decompress(self._dec(r["result"])).decode("utf-8"))
        src = self._dec(r["source"]) if r["source"] else None
        return DocumentResult.from_dict(data, doc_id), src

    def list_documents(self) -> list[dict]:
        rows = self.conn.execute("SELECT id,name,created_at,n_pages,avg_conf,engine,languages FROM documents "
                                 "ORDER BY id DESC").fetchall()
        return [self._row(r) for r in rows]

    def _row(self, r) -> dict:
        d = dict(r)
        d["name"] = self._dec(d["name"]).decode("utf-8")
        return d

    def search(self, query: str) -> list[dict]:
        tokens = re.findall(r"\w+", query.lower(), flags=re.UNICODE)
        if not tokens:
            return self.list_documents()
        if self.fts and not self.encrypted:
            q = " ".join(f'"{t}"*' for t in tokens)
            rows = self.conn.execute(
                "SELECT d.id,d.name,d.created_at,d.n_pages,d.avg_conf,d.engine,d.languages FROM docs_fts f "
                "JOIN documents d ON d.id=f.rowid WHERE docs_fts MATCH ? ORDER BY rank", (q,)).fetchall()
            return [self._row(r) for r in rows]
        out = []
        for r in self.conn.execute("SELECT id,name,created_at,n_pages,avg_conf,engine,languages,text FROM documents "
                                   "ORDER BY id DESC").fetchall():
            hay = (self._dec(r["name"]).decode("utf-8") + " " + self._dec(r["text"] or b"").decode("utf-8")).lower()
            if all(t in hay for t in tokens):
                d = dict(r)
                d.pop("text")
                d["name"] = self._dec(d["name"]).decode("utf-8")
                out.append(d)
        return out

    def delete_document(self, doc_id: int) -> None:
        self.conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        if self.fts:
            self.conn.execute("DELETE FROM docs_fts WHERE rowid=?", (doc_id,))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def _urandom(n: int) -> bytes:
    import os
    return os.urandom(n)

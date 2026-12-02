"""Jaminan offline: tidak ada impor jaringan di kode runtime & tidak ada koneksi saat bekerja."""
import ast
import socket
from pathlib import Path

import pytest

from localocr.config import Config
from localocr.core.source import DocumentSource
from localocr.export import export_document
from localocr.postprocess import SpellSuggester
from localocr.storage.db import Database

PKG = Path(__file__).resolve().parent.parent / "localocr"
FORBIDDEN = {"socket", "urllib", "http", "requests", "httpx", "aiohttp", "ftplib", "smtplib", "telnetlib",
             "websocket", "websockets", "webbrowser", "xmlrpc", "asyncio.subprocess"}
FORBIDDEN_QT = {"QtNetwork", "QtWebEngineCore", "QtWebEngineWidgets", "QtWebChannel", "QtWebSockets", "QtWebView"}
ALLOWED_FILES = {"setup_models.py"}      # satu-satunya modul yang mengunduh model (dijalankan manual)


def _imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                yield a.name
        elif isinstance(n, ast.ImportFrom):
            yield (n.module or "") + "." + ",".join(a.name for a in n.names)


def test_runtime_modules_import_no_network_libraries():
    offenders = []
    for f in PKG.rglob("*.py"):
        if f.name in ALLOWED_FILES:
            continue
        for imp in _imports(f):
            root = imp.split(".")[0]
            if root in FORBIDDEN or any(q in imp for q in FORBIDDEN_QT):
                offenders.append((str(f.relative_to(PKG)), imp))
    assert not offenders, offenders


def test_download_code_is_isolated_to_setup_models():
    users = [f.name for f in PKG.rglob("*.py") if "urllib.request" in f.read_text(encoding="utf-8")]
    assert users == ["setup_models.py"]


def test_full_workflow_works_with_network_blocked(monkeypatch, tmp_path, samples):
    def blocked(*a, **k):
        raise AssertionError("Akses jaringan terdeteksi!")
    for name in ("connect", "connect_ex", "sendto", "bind"):
        monkeypatch.setattr(socket.socket, name, blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)

    from localocr.core.pipeline import OCRPipeline   # engine baru dibuat saat jaringan diblokir
    cfg = Config.load()
    cfg.data_dir = str(tmp_path)
    pipe = OCRPipeline(cfg)
    doc = pipe.process_file(samples / "scan.pdf")
    assert "produksi padi" in doc.pages[0].lines[0].text + " " + doc.pages[0].lines[1].text
    db = Database(tmp_path / "h.db", password="pw")
    db.add_document(doc, (samples / "scan.pdf").read_bytes())
    assert db.search("padi")
    export_document(doc, tmp_path / "x", ["txt", "docx", "json", "pdf"], DocumentSource.from_path(samples / "scan.pdf"), cfg)
    sp = SpellSuggester(["ind", "eng"], cfg.dict_path)
    sp.suggest_page(doc.pages[0])

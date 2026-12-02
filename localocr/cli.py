"""Antarmuka baris perintah: python -m localocr <perintah>."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config
from .errors import LocalOCRError
from .logging_setup import setup_logging


def _collect(inputs: list[str]) -> list[Path]:
    from .core.source import is_supported
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.is_file() and is_supported(f))
        else:
            files.append(p)
    return files


def cmd_run(args, cfg: Config) -> int:
    from .core.pipeline import OCRPipeline
    from .export import export_document
    if args.lang:
        cfg.languages = args.lang
    if args.engine:
        cfg.engine = args.engine
    if args.no_preprocess:
        cfg.preprocess.enabled = False
    if args.binarize:
        cfg.preprocess.binarize = args.binarize
    files = _collect(args.inputs)
    if not files:
        print("Tidak ada file masukan yang didukung.", file=sys.stderr)
        return 2
    pipe = OCRPipeline(cfg)
    out_dir = Path(args.out) if args.out else cfg.output_path
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = [f.strip() for f in args.format.split(",") if f.strip()]
    store = None
    if args.save_history:
        from .storage.db import Database
        store = Database(cfg.db_path, password=args.password)
    rc = 0
    for f in files:
        try:
            doc = pipe.process_file(f)
        except LocalOCRError as e:
            print(f"[GAGAL] {f}: {e}", file=sys.stderr)
            rc = 1
            continue
        from .core.source import DocumentSource
        written = export_document(doc, out_dir / Path(f).stem, formats, DocumentSource.from_path(f, cfg.max_megapixels), cfg)
        flagged = sum(1 for p in doc.pages for w in p.words if w.conf < cfg.confidence_threshold)
        total = sum(len(p.words) for p in doc.pages)
        print(f"[OK] {f}: {len(doc.pages)} hal, {total} kata, conf rata-rata {doc.mean_conf:.1f}%, "
              f"{flagged} kata < {cfg.confidence_threshold:.0f}% perlu diperiksa -> {', '.join(str(p) for p in written)}")
        if store:
            store.add_document(doc, Path(f).read_bytes())
    return rc


def cmd_setup_models(args, cfg: Config) -> int:
    from .setup_models import setup_models
    return setup_models(cfg, args.langs.split(","), best=not args.fast, allow_download=not args.no_download)


def cmd_eval(args, cfg: Config) -> int:
    from .evaluate import main as eval_main
    return eval_main([args.samples] + (["--binarize", args.binarize] if args.binarize else []), cfg)


def cmd_history(args, cfg: Config) -> int:
    from .storage.db import Database
    db = Database(cfg.db_path, password=args.password)
    rows = db.search(args.query) if args.query else db.list_documents()
    for r in rows:
        print(f"{r['id']:>4}  {r['created_at']}  {r['n_pages']:>3} hal  {r['avg_conf']:.1f}%  {r['name']}")
    return 0


def cmd_gui(args, cfg: Config) -> int:
    from .gui.app import run_gui
    return run_gui(cfg)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="localocr", description="OCR lokal (offline)")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="OCR file/folder dari baris perintah")
    r.add_argument("inputs", nargs="+")
    r.add_argument("--lang", help="mis. ind+eng")
    r.add_argument("--engine", choices=["tesseract", "paddle"])
    r.add_argument("--out", help="folder keluaran")
    r.add_argument("--format", default="txt,json", help="txt,docx,json,pdf (pisah koma)")
    r.add_argument("--no-preprocess", action="store_true")
    r.add_argument("--binarize", choices=["none", "otsu", "sauvola", "adaptive"])
    r.add_argument("--save-history", action="store_true", help="simpan juga ke database lokal")
    r.add_argument("--password", help="password database terenkripsi")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("setup-models", help="siapkan model ke ./models (unduh sekali)")
    s.add_argument("--langs", default="eng,ind")
    s.add_argument("--fast", action="store_true", help="pakai model 'fast' (lebih kecil, kurang akurat)")
    s.add_argument("--no-download", action="store_true", help="hanya salin dari instalasi Tesseract sistem")
    s.set_defaults(fn=cmd_setup_models)

    e = sub.add_parser("eval", help="hitung CER/WER pada folder sampel")
    e.add_argument("samples", nargs="?", default="tests/samples")
    e.add_argument("--binarize", choices=["none", "otsu", "sauvola", "adaptive"])
    e.set_defaults(fn=cmd_eval)

    h = sub.add_parser("history", help="lihat/cari riwayat")
    h.add_argument("query", nargs="?")
    h.add_argument("--password")
    h.set_defaults(fn=cmd_history)

    g = sub.add_parser("gui", help="jalankan aplikasi desktop")
    g.set_defaults(fn=cmd_gui)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config.load()
    setup_logging(cfg.data_path / "logs")
    try:
        return args.fn(args, cfg)
    except LocalOCRError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

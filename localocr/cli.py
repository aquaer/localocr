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
    from .core.batch import assign_stems, run_batch
    from .core.pipeline import OCRPipeline
    from .core.source import DocumentSource
    from .export import export_document
    if args.lang:
        cfg.languages = args.lang
    if args.engine:
        cfg.engine = args.engine
    if args.no_preprocess:
        cfg.preprocess.enabled = False
    if args.binarize:
        cfg.preprocess.binarize = args.binarize
    files = list(dict.fromkeys(_collect(args.inputs)))        # buang duplikat, pertahankan urutan
    if not files:
        print("Tidak ada file masukan yang didukung.", file=sys.stderr)
        return 2
    formats = [f.strip() for f in args.format.split(",") if f.strip()]
    out_dir = Path(args.out) if args.out else cfg.output_path
    out_dir.mkdir(parents=True, exist_ok=True)
    stems = assign_stems(files)                               # scan.png & scan.pdf -> scan, scan_2 (tidak saling menimpa)

    skipped = 0
    if args.skip_existing:
        todo = []
        for f in files:
            if all((out_dir / f"{stems[str(f)]}.{fmt}").exists() for fmt in formats):
                skipped += 1
            else:
                todo.append(f)
        files = todo
        if skipped:
            print(f"[LEWATI] {skipped} file sudah punya keluaran ({args.format}).")
        if not files:
            return 0

    store = None
    if args.save_history:
        from .storage.db import Database
        store = Database(cfg.db_path, password=args.password)
    workers = args.workers if args.workers else cfg.workers
    pipe = OCRPipeline(cfg)
    n = len(files)
    processed = 0
    export_failures: list[tuple[str, str]] = []

    def on_done(i, path, doc, data):
        nonlocal processed
        processed += 1
        base = out_dir / stems[path]
        try:
            written = export_document(doc, base, formats, DocumentSource(data, Path(path).name, cfg.max_megapixels), cfg)
        except Exception as e:                                # gagal ekspor satu file tidak menghentikan batch
            export_failures.append((path, f"ekspor gagal: {e}"))
            print(f"[GAGAL] {path}: ekspor gagal: {e}", file=sys.stderr)
            return
        flagged = sum(1 for p in doc.pages for w in p.words if w.conf < cfg.confidence_threshold)
        total = sum(len(p.words) for p in doc.pages)
        print(f"[{processed}/{n}] OK {path}: {len(doc.pages)} hal, {total} kata, "
              f"conf {doc.mean_conf:.1f}%, {flagged} kata < {cfg.confidence_threshold:.0f}% perlu diperiksa "
              f"-> {', '.join(p.name for p in written)}")
        if store:
            store.add_document(doc, data)

    def on_fail(i, path, msg):
        nonlocal processed
        processed += 1
        print(f"[GAGAL] {path}: {msg}", file=sys.stderr)

    summary = run_batch(pipe, files, workers, on_done=on_done, on_fail=on_fail)
    failed = summary.failed + export_failures
    print(f"\nSelesai: {len(summary.ok) - len(export_failures)} berhasil, {len(failed)} gagal"
          f"{f', {skipped} dilewati' if skipped else ''} dalam {summary.elapsed:.1f} dtk "
          f"(pekerja paralel: {min(workers, n)}). Keluaran: {out_dir}")
    if failed:
        print("File gagal:", file=sys.stderr)
        for p, m in failed:
            print(f"  - {p}: {m}", file=sys.stderr)
    return 1 if failed else 0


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
    r.add_argument("--workers", type=int, default=0, help="jumlah file diproses paralel (default: dari config, 1)")
    r.add_argument("--skip-existing", action="store_true", help="lewati file yang keluarannya sudah ada (lanjutkan batch)")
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

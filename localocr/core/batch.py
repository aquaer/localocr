"""Pemrosesan banyak file (bulk): paralel opsional, lanjut meski ada file gagal, bisa dibatalkan.

Semua callback dipanggil dari thread PEMANGGIL ``run_batch`` (bukan thread pekerja), sehingga aman
dipakai untuk menulis ke database SQLite atau memancarkan sinyal Qt.
"""
from __future__ import annotations

import logging
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

from ..errors import LocalOCRError
from .models import DocumentResult
from .pipeline import OCRPipeline
from .source import DocumentSource

log = logging.getLogger("localocr.batch")


@dataclass
class BatchSummary:
    ok: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)   # (path, pesan)
    cancelled: bool = False
    not_started: int = 0
    elapsed: float = 0.0

    def line(self) -> str:
        s = f"{len(self.ok)} berhasil, {len(self.failed)} gagal"
        if self.cancelled:
            s += f", dibatalkan ({self.not_started} belum diproses)"
        return s + f" dalam {self.elapsed:.1f} dtk"


def unique_stem(name: str, used: set[str]) -> str:
    """Nama dasar keluaran yang belum dipakai: scan, scan_2, scan_3 ... (hindari saling menimpa)."""
    stem = Path(name).stem
    cand, n = stem, 2
    while cand.lower() in used:
        cand = f"{stem}_{n}"
        n += 1
    used.add(cand.lower())
    return cand


def assign_stems(paths: Sequence[Path | str]) -> dict[str, str]:
    """path -> nama dasar keluaran unik, deterministik menurut urutan ``paths``."""
    used: set[str] = set()
    return {str(p): unique_stem(Path(p).name, used) for p in paths}


def effective_workers(requested: int, n_files: int) -> int:
    return max(1, min(int(requested or 1), max(1, n_files), os.cpu_count() or 1))


def run_batch(pipeline: OCRPipeline, paths: Sequence[Path | str], workers: int = 1,
              on_start: Optional[Callable[[int, str], None]] = None,
              on_progress: Optional[Callable[[int, int, int], None]] = None,
              on_done: Optional[Callable[[int, str, DocumentResult, bytes], None]] = None,
              on_fail: Optional[Callable[[int, str, str], None]] = None,
              cancel: Optional[Callable[[], bool]] = None) -> BatchSummary:
    """Proses ``paths``. Callback: on_start(i, path), on_progress(i, halaman_selesai, total_halaman),
    on_done(i, path, doc, bytes_sumber), on_fail(i, path, pesan)."""
    paths = [str(p) for p in paths]
    summary = BatchSummary()
    t0 = time.time()
    n_workers = effective_workers(workers, len(paths))
    events: "queue.Queue[tuple]" = queue.Queue()
    stop = threading.Event()
    is_cancelled = lambda: stop.is_set() or bool(cancel and cancel())  # noqa: E731

    def work(i: int, path: str) -> None:
        if is_cancelled():
            events.put(("skipped", i, path))
            return
        events.put(("start", i, path))
        try:
            data = Path(path).read_bytes()
            src = DocumentSource(data, Path(path).name, pipeline.cfg.max_megapixels)
            try:
                doc = pipeline.process_source(
                    src, lambda k, n, m: events.put(("page", i, k, n)), is_cancelled)
            finally:
                src.close()
            if is_cancelled():            # hasil sebagian dibuang, bukan dianggap selesai
                events.put(("skipped", i, path))
            else:
                events.put(("done", i, path, doc, data))
        except (LocalOCRError, OSError) as e:
            log.warning("Gagal: %s: %s", path, e)
            events.put(("fail", i, path, str(e)))
        except Exception as e:           # error tak terduga pada satu file tidak boleh menghentikan batch
            log.exception("Error tak terduga pada %s", path)
            events.put(("fail", i, path, f"Error tak terduga: {e}"))

    # Tesseract sendiri memakai beberapa thread; dengan banyak pekerja, batasi agar tidak oversubscribe CPU.
    prev_omp = os.environ.get("OMP_THREAD_LIMIT")
    if n_workers > 1:
        os.environ["OMP_THREAD_LIMIT"] = "1"
    try:
        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="ocr") as pool:
            for i, p in enumerate(paths):
                pool.submit(work, i, p)
            finished = 0
            while finished < len(paths):
                if cancel and cancel():
                    stop.set()
                try:
                    ev = events.get(timeout=0.1)
                except queue.Empty:
                    continue
                kind = ev[0]
                if kind == "start" and on_start:
                    on_start(ev[1], ev[2])
                elif kind == "page" and on_progress:
                    on_progress(ev[1], ev[2], ev[3])
                elif kind == "done":
                    finished += 1
                    summary.ok.append(ev[2])
                    if on_done:
                        on_done(ev[1], ev[2], ev[3], ev[4])
                elif kind == "fail":
                    finished += 1
                    summary.failed.append((ev[2], ev[3]))
                    if on_fail:
                        on_fail(ev[1], ev[2], ev[3])
                elif kind == "skipped":
                    finished += 1
                    summary.not_started += 1
    finally:
        if n_workers > 1:
            if prev_omp is None:
                os.environ.pop("OMP_THREAD_LIMIT", None)
            else:
                os.environ["OMP_THREAD_LIMIT"] = prev_omp
    summary.cancelled = stop.is_set() or bool(cancel and cancel())
    summary.elapsed = time.time() - t0
    return summary

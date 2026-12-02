import os
import shutil
import threading

import pytest

from localocr.core.batch import assign_stems, effective_workers, run_batch, unique_stem
from localocr.export.common import document_plain_text


@pytest.fixture
def folder(tmp_path, samples):
    d = tmp_path / "in"
    d.mkdir()
    for n in ("clean_id.png", "clean_en.png", "two_col.png", "lowres.png", "scan.pdf", "textlayer.pdf"):
        shutil.copy(samples / n, d / n)
    (d / "rusak.png").write_bytes(b"bukan gambar" * 10)
    (d / "kosong.png").write_bytes(b"")
    return d


def collect(pipeline, paths, workers=1, cancel=None):
    res = {"done": {}, "fail": {}, "threads": set(), "started": [], "pages": []}

    def done(i, p, doc, data):
        res["threads"].add(threading.current_thread())
        res["done"][p] = document_plain_text(doc)
        assert data

    def fail(i, p, msg):
        res["threads"].add(threading.current_thread())
        res["fail"][p] = msg

    s = run_batch(pipeline, paths, workers, on_start=lambda i, p: res["started"].append(i),
                  on_progress=lambda i, k, n: res["pages"].append((i, k, n)), on_done=done, on_fail=fail, cancel=cancel)
    return s, res


def test_mixed_batch_continues_after_failures(pipeline, folder):
    paths = sorted(folder.iterdir())
    s, r = collect(pipeline, paths, workers=1)
    assert len(s.ok) == 6 and len(s.failed) == 2 and not s.cancelled
    assert {os.path.basename(p) for p, _ in s.failed} == {"rusak.png", "kosong.png"}
    assert set(r["done"]) | set(r["fail"]) == {str(p) for p in paths}
    assert any(k == n == 2 for _, k, n in r["pages"]) or r["pages"]       # ada laporan progres halaman


def test_callbacks_run_in_calling_thread(pipeline, folder):
    _, r = collect(pipeline, sorted(folder.iterdir()), workers=3)
    assert r["threads"] == {threading.current_thread()}


def test_parallel_results_identical_to_sequential(pipeline, folder):
    paths = sorted(folder.iterdir())
    _, seq = collect(pipeline, paths, workers=1)
    _, par = collect(pipeline, paths, workers=4)
    assert seq["done"] == par["done"]
    assert set(seq["fail"]) == set(par["fail"])


def test_many_pdfs_in_parallel_do_not_crash(pipeline, samples, tmp_path):
    """Regresi/keamanan: MuPDF tidak thread-safe; beberapa PDF paralel harus tetap benar."""
    paths = []
    for i in range(5):
        for name in ("scan.pdf", "textlayer.pdf"):
            d = tmp_path / f"{i}_{name}"
            shutil.copy(samples / name, d)
            paths.append(d)
    s, r = collect(pipeline, paths, workers=4)
    assert len(s.ok) == 10 and not s.failed
    scan = {t for p, t in r["done"].items() if p.endswith("scan.pdf")}
    text = {t for p, t in r["done"].items() if p.endswith("textlayer.pdf")}
    assert len(scan) == 1 and len(text) == 1                             # semua salinan menghasilkan teks sama
    assert "produksi padi nasional" in next(iter(scan))


def test_cancel_stops_remaining_files(pipeline, folder):
    paths = sorted(folder.glob("*.png"))[:6]
    count = {"n": 0}
    s = run_batch(pipeline, paths, 1, on_done=lambda *a: count.__setitem__("n", count["n"] + 1),
                  cancel=lambda: count["n"] >= 1)                # batalkan setelah satu file selesai
    assert s.cancelled and count["n"] >= 1
    assert s.not_started >= 1
    assert len(s.ok) + len(s.failed) + s.not_started == len(paths)   # setiap file terhitung tepat sekali


def test_empty_and_omp_env_restored(pipeline, folder):
    before = os.environ.get("OMP_THREAD_LIMIT")
    s = run_batch(pipeline, [], 4)
    assert not s.ok and not s.failed
    run_batch(pipeline, sorted(folder.glob("clean_*.png")), 2)
    assert os.environ.get("OMP_THREAD_LIMIT") == before


def test_unique_stems():
    used = set()
    assert [unique_stem(n, used) for n in ("scan.png", "scan.pdf", "SCAN.jpg", "a.png", "scan.tif")] == \
        ["scan", "scan_2", "SCAN_3", "a", "scan_4"]
    m = assign_stems(["x/scan.png", "y/scan.png", "z/other.png"])
    assert m == {"x/scan.png": "scan", "y/scan.png": "scan_2", "z/other.png": "other"}


def test_effective_workers():
    assert effective_workers(0, 5) == 1 and effective_workers(8, 3) <= 3 and effective_workers(2, 0) == 1
    assert effective_workers(999, 999) <= (os.cpu_count() or 1)

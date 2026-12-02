import shutil

import pytest

from localocr import cli


@pytest.fixture(autouse=True)
def quiet_logging(monkeypatch):
    monkeypatch.setattr(cli, "setup_logging", lambda *a, **k: None)   # jangan tulis log ke folder repo


@pytest.fixture
def inputs(tmp_path, samples):
    d = tmp_path / "in"
    (d / "a").mkdir(parents=True); (d / "b").mkdir()
    shutil.copy(samples / "clean_en.png", d / "a" / "scan.png")
    shutil.copy(samples / "lowres.png", d / "b" / "scan.png")
    shutil.copy(samples / "scan.pdf", d / "scan.pdf")
    shutil.copy(samples / "two_col.png", d / "two_col.png")
    return d


def test_bulk_run_unique_names_and_parallel(inputs, tmp_path, capsys):
    out = tmp_path / "out"
    rc = cli.main(["run", str(inputs), "--out", str(out), "--format", "txt,json", "--workers", "3"])
    assert rc == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted(f"{s}.{e}" for s in ("scan", "scan_2", "scan_3", "two_col") for e in ("txt", "json"))
    t = {s: (out / f"{s}.txt").read_text(encoding="utf-8") for s in ("scan", "scan_2", "scan_3")}
    assert len(set(t.values())) == 3                        # tiga berkas berbeda, tidak saling menimpa
    assert "Optical character recognition" in t["scan"] and "Pada tahun 2023" in t["scan_3"]   # a/scan.png, scan.pdf
    assert len(t["scan_2"]) < len(t["scan"])                # b/scan.png = lowres (2 paragraf)
    assert "4 berhasil, 0 gagal" in capsys.readouterr().out


def test_bulk_failure_exit_code_but_others_done(inputs, tmp_path, capsys):
    (inputs / "rusak.png").write_bytes(b"sampah" * 20)
    out = tmp_path / "out"
    rc = cli.main(["run", str(inputs), "--out", str(out), "--format", "txt"])
    assert rc == 1
    assert (out / "two_col.txt").exists() and (out / "scan.txt").exists()
    cap = capsys.readouterr()
    assert "4 berhasil, 1 gagal" in cap.out and "rusak.png" in cap.err


def test_skip_existing_resumes(inputs, tmp_path, capsys):
    out = tmp_path / "out"
    assert cli.main(["run", str(inputs), "--out", str(out), "--format", "txt"]) == 0
    first = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    (out / "two_col.txt").unlink()                                       # satu keluaran hilang
    capsys.readouterr()
    assert cli.main(["run", str(inputs), "--out", str(out), "--format", "txt", "--skip-existing"]) == 0
    o = capsys.readouterr().out
    assert "3 file sudah punya keluaran" in o and "1 berhasil" in o
    assert (out / "two_col.txt").exists()
    assert all((out / n).stat().st_mtime_ns == t for n, t in first.items() if n != "two_col.txt")   # sisanya tidak disentuh


def test_duplicate_inputs_processed_once(inputs, tmp_path, capsys):
    f = inputs / "two_col.png"
    assert cli.main(["run", str(f), str(f), str(inputs / "two_col.png"), "--out", str(tmp_path / "o"), "--format", "txt"]) == 0
    assert "1 berhasil" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == ["two_col.txt"]


def test_no_supported_inputs(tmp_path, capsys):
    (tmp_path / "x.docx").write_text("x")
    assert cli.main(["run", str(tmp_path), "--out", str(tmp_path / "o")]) == 2

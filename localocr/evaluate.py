"""Evaluasi akurasi OCR: CER (Character Error Rate) dan WER (Word Error Rate).

    python -m localocr.evaluate tests/samples
    python -m localocr eval tests/samples --binarize sauvola

Setiap `nama.png|jpg|pdf` dibandingkan dengan `nama.txt` (ground truth). Spasi/baris baru
dinormalisasi (dipadatkan menjadi satu spasi) agar pembungkusan baris tidak dihitung salah.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from .config import Config
from .core.models import DocumentResult


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Jarak Levenshtein (sisip/hapus/ganti = 1) dengan memori O(min(n, m))."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate = jarak edit karakter / panjang referensi."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate = jarak edit kata / jumlah kata referensi."""
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def accuracy_pct(rate: float) -> float:
    """Akurasi (%) = 100 * (1 - rate), minimal 0."""
    return max(0.0, 100.0 * (1.0 - rate))


def document_text(doc: DocumentResult) -> str:
    from .export.common import document_plain_text
    return document_plain_text(doc)


@dataclass
class EvalRow:
    name: str
    cer: float
    wer: float
    n_chars: int
    n_words: int
    mean_conf: float
    steps: str = ""

    @property
    def char_acc(self) -> float:
        return accuracy_pct(self.cer)

    @property
    def word_acc(self) -> float:
        return accuracy_pct(self.wer)


def evaluate_file(pipeline, path: Path, truth: str) -> EvalRow:
    doc = pipeline.process_file(path)
    hyp = document_text(doc)
    steps = ",".join(s for p in doc.pages[:1] for s in p.preprocess_info.get("steps", []))
    return EvalRow(path.name, cer(truth, hyp), wer(truth, hyp), len(normalize(truth)),
                   len(normalize(truth).split()), doc.mean_conf, steps)


def evaluate_dir(pipeline, directory: Path, skip: Sequence[str] = ("table",)) -> list[EvalRow]:
    rows = []
    for gt in sorted(directory.glob("*.txt")):
        if gt.stem in skip:
            continue
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".pdf"):
            img = gt.with_suffix(ext)
            if img.exists():
                rows.append(evaluate_file(pipeline, img, gt.read_text(encoding="utf-8")))
                break
    return rows


def format_report(rows: list[EvalRow]) -> str:
    out = [f"{'berkas':<20}{'CER':>8}{'WER':>8}{'akurasi karakter':>18}{'akurasi kata':>14}{'conf':>7}"]
    out.append("-" * len(out[0]))
    for r in rows:
        out.append(f"{r.name:<20}{r.cer * 100:>7.2f}%{r.wer * 100:>7.2f}%{r.char_acc:>17.2f}%{r.word_acc:>13.2f}%{r.mean_conf:>6.1f}")
    if rows:
        tc = sum(r.n_chars for r in rows)
        tw = sum(r.n_words for r in rows)
        mc = sum(r.cer * r.n_chars for r in rows) / tc
        mw = sum(r.wer * r.n_words for r in rows) / tw
        out.append("-" * len(out[0]))
        out.append(f"{'TOTAL (berbobot)':<20}{mc * 100:>7.2f}%{mw * 100:>7.2f}%{accuracy_pct(mc):>17.2f}%{accuracy_pct(mw):>13.2f}%")
    return "\n".join(out)


def main(argv: Optional[list[str]] = None, cfg: Optional[Config] = None) -> int:
    ap = argparse.ArgumentParser(prog="localocr.evaluate")
    ap.add_argument("samples", nargs="?", default="tests/samples")
    ap.add_argument("--binarize", choices=["none", "otsu", "sauvola", "adaptive"])
    ap.add_argument("--no-preprocess", action="store_true")
    args = ap.parse_args(argv)
    cfg = cfg or Config.load()
    if args.binarize:
        cfg.preprocess.binarize = args.binarize
    if args.no_preprocess:
        cfg.preprocess.enabled = False
    from .core.pipeline import OCRPipeline
    rows = evaluate_dir(OCRPipeline(cfg), Path(args.samples))
    print(format_report(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())

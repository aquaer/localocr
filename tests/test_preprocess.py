import cv2
import numpy as np
import pytest

from localocr.config import PreprocessConfig
from localocr.preprocessing.steps import (estimate_skew, find_document_quad, preprocess, remove_shadow, to_gray)


def _load(samples, name):
    return cv2.imread(str(samples / name), cv2.IMREAD_COLOR)


@pytest.mark.parametrize("angle", [-6.0, -2.5, 1.0, 4.0, 9.0])
def test_estimate_skew_recovers_rotation(samples, angle):
    gray = to_gray(_load(samples, "clean_id.png"))
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(gray, m, (w, h), borderValue=255)
    # putar `angle` -> koreksi yang benar adalah -angle
    assert estimate_skew(rotated) == pytest.approx(-angle, abs=0.35)


def test_no_skew_on_straight_page(samples):
    assert abs(estimate_skew(to_gray(_load(samples, "clean_id.png")))) < 0.3


def test_perspective_detected_only_for_photo(samples):
    assert find_document_quad(to_gray(_load(samples, "photo.jpg"))) is not None
    assert find_document_quad(to_gray(_load(samples, "clean_id.png"))) is None


def test_noisy_shaded_scan_is_not_mistaken_for_photo(samples):
    """Regresi: scan miring + noise kuat + bayangan pernah dianggap foto berperspektif (CER 36%)."""
    gray = to_gray(_load(samples, "noisy_shadow.png"))
    assert find_document_quad(gray) is None
    res = preprocess(cv2.imread(str(samples / "noisy_shadow.png")), PreprocessConfig())
    assert "perspective" not in res.info["steps"]


def test_upscale_for_low_resolution(samples):
    img = _load(samples, "lowres.png")
    res = preprocess(img, PreprocessConfig())
    assert any(s.startswith("upscale") for s in res.info["steps"])
    assert res.image.shape[0] > img.shape[0] * 1.5
    assert res.info["effective_dpi"] < 200


def test_no_upscale_at_300dpi(samples):
    res = preprocess(_load(samples, "clean_id.png"), PreprocessConfig())
    assert not any(s.startswith("upscale") for s in res.info["steps"])


def test_shadow_removal_flattens_background(samples):
    clean = to_gray(_load(samples, "clean_id.png")).astype(np.float32)
    h, w = clean.shape
    xx = np.linspace(0.35, 1.0, w, dtype=np.float32)[None, :]          # bayangan kuat kiri -> kanan
    shaded = np.clip(clean * xx, 0, 255).astype(np.uint8)
    flat = remove_shadow(shaded)

    def bg(a):
        return float(np.median(a[20:80, 20:80])), float(np.median(a[-80:-20, -80:-20]))
    b0, b1 = bg(shaded), bg(flat)
    assert abs(b0[0] - b0[1]) > 100          # prasyarat: sebelum, kiri jauh lebih gelap
    assert abs(b1[0] - b1[1]) < 12           # sesudah: rata
    assert min(b1) > 235                     # dan latar kembali putih


def test_binarize_modes_output_binary(samples):
    img = _load(samples, "skewed_noisy.png")
    for mode in ("otsu", "sauvola", "adaptive"):
        res = preprocess(img, PreprocessConfig(binarize=mode))
        assert set(np.unique(res.image)) <= {0, 255}


def test_disabled_returns_gray_identity(samples):
    img = _load(samples, "clean_id.png")
    res = preprocess(img, PreprocessConfig(enabled=False))
    assert res.image.shape == img.shape[:2]
    assert np.allclose(res.matrix, np.eye(3))


@pytest.mark.parametrize("name", ["skewed_noisy.png", "photo.jpg", "lowres.png"])
def test_boxes_map_back_onto_ink_in_original(pipeline, samples, name):
    """Kotak kata (koordinat asli) harus benar-benar menutupi tinta pada gambar asli."""
    page = pipeline.process_file(samples / name).pages[0]
    gray = to_gray(_load(samples, name)).astype(np.float32)
    words = page.words
    assert len(words) > 30
    thr = np.percentile(gray, 10) + 0.5 * (np.percentile(gray, 90) - np.percentile(gray, 10))
    hits = 0
    for w in words:
        x0, y0, x1, y1 = w.bbox
        assert 0 <= x0 < x1 <= page.width and 0 <= y0 < y1 <= page.height
        if (gray[y0:y1, x0:x1] < thr).mean() > 0.02:
            hits += 1
    assert hits / len(words) > 0.97

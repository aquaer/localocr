import pytest

from localocr.evaluate import accuracy_pct, cer, edit_distance, normalize, wer


def test_edit_distance_basic():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "abc") == 0
    assert edit_distance(["a", "b"], ["a", "c", "d"]) == 2


def test_cer_wer_known_values():
    assert cer("abcd", "abcd") == 0.0
    assert cer("abcd", "abXd") == pytest.approx(0.25)
    assert wer("satu dua tiga empat", "satu dua tiga") == pytest.approx(0.25)
    assert wer("a b c", "a x c") == pytest.approx(1 / 3)


def test_whitespace_normalised():
    assert normalize("a  b\n\n c\t") == "a b c"
    assert cer("a b\nc", "a  b c") == 0.0


def test_empty_reference():
    assert cer("", "") == 0.0
    assert cer("", "x") == 1.0
    assert wer("", "x") == 1.0


def test_accuracy_pct_clipped():
    assert accuracy_pct(0.02) == pytest.approx(98.0)
    assert accuracy_pct(1.7) == 0.0

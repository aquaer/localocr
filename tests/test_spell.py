import copy
from pathlib import Path

import pytest

from localocr.core.edit import replace_word
from localocr.export.common import document_plain_text
from localocr.postprocess import SpellSuggester

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def sp():
    s = SpellSuggester(["ind", "eng"], ROOT / "models" / "dict")
    assert s.available
    return s


def test_dictionary_loaded_for_both_languages(sp):
    assert sp.loaded == ["eng", "ind"]


@pytest.mark.parametrize("tok,conf,expected", [
    ("2O23,", 95, "2023,"), ("1O.5OO", 95, "10.500"), ("rnodern", 80, "modern"), ("He11o", 70, "Hello"),
    ("rnenurunkan", 60, "menurunkan"),
])
def test_corrections_suggested(sp, tok, conf, expected):
    got = sp.suggest_token(tok, conf)
    assert got and got[0] == expected


@pytest.mark.parametrize("tok,conf", [
    ("produksi", 40), ("Pemerintah", 95), ("tahun", 99), ("GKG", 50), ("Rp13.500", 90), ("2023", 60),
    ("Jakarta,", 55), ("(BPS)", 70), ("beras", 30),
])
def test_known_or_safe_tokens_untouched(sp, tok, conf):
    assert sp.suggest_token(tok, conf) is None


def test_suggestions_do_not_change_text_until_applied(sp, results):
    doc = copy.deepcopy(results("clean_id.png"))
    page = doc.pages[0]
    page.lines[0].words[0].text = "Pada"      # tidak diubah
    page.lines[1].words[0].text = "kemudlan"  # salah baca
    page.lines[1].words[0].conf = 55
    sugg = sp.suggest_page(page)
    hit = [s for s in sugg if s.original == "kemudlan"]
    assert hit and hit[0].suggestion == "kemudian"
    assert page.edited is None                    # saran tidak mengubah apa pun
    assert replace_word(page, hit[0].line_id, hit[0].word_index, hit[0].suggestion)
    assert "kemudian" in document_plain_text(doc)

"""Run with:  pytest -q"""
from preprocess import clean_text, remove_leakage


def test_removes_reuters_dateline():
    out = clean_text("WASHINGTON (Reuters) - The senate passed the bill on Monday")
    assert "reuters" not in out
    assert "washington" not in out


def test_removes_featured_image_tag():
    out = clean_text("Big story today. Featured image via Getty Images")
    assert "featured" not in out and "getty" not in out


def test_leak_flag_off_keeps_reuters():
    assert "reuters" in clean_text("Officials said (Reuters) it is true", remove_leak=False)


def test_strips_urls_html_numbers():
    out = clean_text("Visit https://example.com <b>now</b> 12345 !!!")
    assert "http" not in out and "<" not in out
    assert not any(ch.isdigit() for ch in out)


def test_returns_string_for_non_string():
    assert isinstance(clean_text(None), str)


def test_remove_leakage_helper():
    assert "(Reuters)" not in remove_leakage("LONDON (Reuters) - Hello")
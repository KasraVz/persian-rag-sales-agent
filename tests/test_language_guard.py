"""
The fact-preservation guard in app/language.py.

The architectural claim is that the LLM phrases but never supplies facts. A
prompt asking nicely is not a guarantee, so the rewrite is checked before it is
served. These tests are that guarantee's proof.
"""

from __future__ import annotations

import httpx
import pytest

from app.language import Phrasing, _facts_preserved, _numbers, phrase

GROUNDED = "• سانسوریا — گلدان ۲۰ — ۴۸۰٬۰۰۰ تومان — موجود"
CITED = "پتوس در نور غیرمستقیم بهترین رشد را دارد.\n\n— منبع: راهنمای نگهداری › پتوس  (شباهت 0.31)"


def test_faithful_rewrite_is_accepted() -> None:
    ok, why = _facts_preserved(
        GROUNDED, "سانسوریا در گلدان ۲۰ با قیمت ۴۸۰٬۰۰۰ تومان موجود است."
    )
    assert ok, why


def test_changed_price_is_rejected() -> None:
    ok, why = _facts_preserved(GROUNDED, "سانسوریا گلدان ۲۰ به قیمت ۵۸۰٬۰۰۰ تومان موجود است.")
    assert not ok and "numbers changed" in why


def test_invented_number_is_rejected() -> None:
    ok, why = _facts_preserved(GROUNDED, "سانسوریا ۴۸۰٬۰۰۰ تومان، گلدان ۲۰، و ۵ عدد در انبار.")
    assert not ok and "invented" in why


def test_dropped_number_is_rejected() -> None:
    ok, why = _facts_preserved(GROUNDED, "سانسوریا موجود است و قیمت مناسبی دارد.")
    assert not ok and "missing" in why


def test_dropped_citation_is_rejected() -> None:
    ok, why = _facts_preserved(CITED, "پتوس در نور غیرمستقیم بهترین رشد را دارد. (شباهت 0.31)")
    assert not ok and "citation" in why


def test_rambling_rewrite_is_rejected() -> None:
    ok, why = _facts_preserved(GROUNDED, GROUNDED + " و همچنین " * 60)
    assert not ok


def test_persian_and_ascii_digits_compare_equal() -> None:
    assert _numbers("قیمت ۴۸۰۰۰۰ تومان") == _numbers("قیمت 480000 تومان")


def test_keyless_phrase_returns_grounded_text_unchanged() -> None:
    result = phrase(GROUNDED, "سانسوریا موجود دارید؟", "db")
    assert result == Phrasing(GROUNDED, "deterministic")


class _FakeResponse:
    """Just enough httpx.Response for phrase() to work against."""

    def __init__(self, content: str) -> None:
        self._content = content
        self.status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"choices": [{"message": {"content": self._content}}]}


class _FakeClient:
    def __init__(self, content: str) -> None:
        self._content = content

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def post(self, path: str, json: dict) -> _FakeResponse:
        return _FakeResponse(self._content)


def _with_model_saying(monkeypatch: pytest.MonkeyPatch, content: str) -> None:
    import app.language as language

    monkeypatch.setattr(language, "available", lambda: True)
    monkeypatch.setattr(language, "_client", lambda: _FakeClient(content))


def test_a_faithful_model_rewrite_is_served(monkeypatch: pytest.MonkeyPatch) -> None:
    faithful = "سانسوریا را در گلدان ۲۰ داریم؛ قیمتش ۴۸۰٬۰۰۰ تومان است و موجود است."
    _with_model_saying(monkeypatch, faithful)
    result = phrase(GROUNDED, "سانسوریا موجود دارید؟", "db")
    assert result.by == "llm"
    assert result.text == faithful


def test_a_model_that_invents_a_price_is_overruled(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The end-to-end guarantee: the model returns a wrong price, and the customer
    is served the database's price anyway.
    """
    _with_model_saying(monkeypatch, "سانسوریا گلدان ۲۰ فقط ۹۹٬۰۰۰ تومان! موجود است.")
    result = phrase(GROUNDED, "سانسوریا موجود دارید؟", "db")
    assert result.by == "deterministic (rejected)"
    assert result.text == GROUNDED, "the grounded price must be what reaches the customer"


def test_a_model_that_drops_the_citation_is_overruled(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_model_saying(monkeypatch, "پتوس در نور غیرمستقیم بهترین رشد را دارد. (شباهت 0.31)")
    result = phrase(CITED, "نور پتوس؟", "kb")
    assert result.by == "deterministic (rejected)"
    assert "منبع" in result.text


def test_a_transport_error_falls_back_instead_of_failing(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.language as language

    class _Broken(_FakeClient):
        def post(self, path: str, json: dict):
            raise httpx.ConnectError("endpoint down")

    monkeypatch.setattr(language, "available", lambda: True)
    monkeypatch.setattr(language, "_client", lambda: _Broken(""))
    result = phrase(GROUNDED, "q", "db")
    assert result.by == "deterministic (error)"
    assert result.text == GROUNDED

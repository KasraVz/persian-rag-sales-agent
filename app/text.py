"""
Persian text normalisation.

Small, boring, and load-bearing. Persian is written with several characters that
look identical but are different code points — Arabic ی/ك against Persian ی/ک —
plus three digit sets and a zero-width non-joiner. Skip this and «سانسوریا»
typed on an Arabic keyboard silently fails to match «سانسوریا» in the database,
and the whole routing layer starts making decisions on text it misread.
"""

from __future__ import annotations

import re
import unicodedata

_DIACRITICS = re.compile(r"[ً-ْـ]")
_WHITESPACE = re.compile(r"\s+")
_FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def fa_norm(text: str | None) -> str:
    """Fold a Persian string into one comparable form."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("ي", "ی").replace("ك", "ک")
    text = _DIACRITICS.sub("", text)
    text = text.replace("‌", " ")  # ZWNJ → space
    text = text.translate(_FA_DIGITS).translate(_AR_DIGITS)
    return _WHITESPACE.sub(" ", text).strip()


def to_fa_digits(text: object) -> str:
    """ASCII digits → Persian digits, for display only."""
    return str(text).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))


def toman(value: object) -> str:
    """
    Render a price in Persian digits with a Persian thousands separator.

    Digits matter: a Persian RTL page that prints «480٬000 تومان» mixes an
    Arabic-Indic separator with Western digits, which reads as broken to a
    Persian speaker. Never invents a number — a non-numeric value renders as a
    dash rather than a guess.
    """
    try:
        grouped = f"{int(value):,}".replace(",", "٬")  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    return to_fa_digits(grouped) + " تومان"


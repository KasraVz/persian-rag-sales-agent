"""
The ONLY module that talks to a language model. Nothing else imports httpx.

Two calls exist here: `embed()` for retrieval vectors, and `phrase()` for
wording. That is the entire surface area of the LLM in this system, and keeping
it that small is the point — you can audit the model's influence by reading one
file.

The contract for `phrase()` is the load-bearing idea:

    The deterministic layer decides WHAT the answer says.
    The model is only allowed to decide HOW it reads.

That is enforced, not merely requested in a prompt. `_facts_preserved()` checks
the rewrite against the grounded original and rejects it if a number changed,
a number appeared, or a number went missing. A model that invents a price gets
its output thrown away and the deterministic text is served instead. Every such
rejection is recorded in the answer log as `phrased_by=deterministic (rejected)`.

Any OpenAI-compatible endpoint works, because these are plain HTTP calls with a
configurable base URL — OpenAI, GapGPT, a local vLLM, anything. There is no
vendor SDK to swap.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import httpx

from app.config import settings

log = logging.getLogger("app.language")

# Persian and ASCII digits alike. Prices and counts are the facts most likely to
# be mangled, and they are always digits.
_DIGITS = re.compile(r"[0-9۰-۹٠-٩]+")
_FA_TO_EN = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

SYSTEM_PROMPT = """تو ویراستار متن یک فروشگاه گیاه آپارتمانی هستی، نه مشاور آن.

متنی که به تو داده می‌شود از پایگاه داده و اسناد فروشگاه ساخته شده و محتوایش
قطعی است. کار تو فقط روان‌تر و طبیعی‌تر کردن بیان آن است.

قواعد سخت:
- هیچ عدد، قیمت، تعداد، وضعیت یا نام گونه‌ای را تغییر نده، اضافه نکن و حذف نکن.
- هیچ اطلاعاتی از دانش خودت اضافه نکن، حتی اگر مطمئنی درست است.
- اگر متن می‌گوید چیزی موجود نیست یا نمی‌داند، همان را بگو. آن را نرم نکن.
- اگر متن خط منبع دارد (خطی که با «— منبع» شروع می‌شود)، آن را عیناً و دست‌نخورده نگه دار.
- اگر متن خط منبع ندارد، هیچ خط منبعی اضافه نکن. حتی «— منبع» خالی هم ننویس.
- فارسی روان و مودبانه بنویس، حداکثر به همان طول متن اصلی.
- فقط متن بازنویسی‌شده را برگردان، بدون توضیح و بدون مقدمه."""


@dataclass(frozen=True)
class Phrasing:
    text: str
    by: str  # "llm" | "deterministic" | "deterministic (rejected)" | "deterministic (error)"


def available() -> bool:
    return settings.has_key


def _client() -> httpx.Client:
    return httpx.Client(
        base_url=settings.openai_base_url,
        headers={
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        },
        timeout=settings.llm_timeout,
    )


# ─────────────────────────────────────────────────────────────── embeddings ────
def embed(texts: list[str]) -> list[list[float]] | None:
    """
    Embed a batch. Returns None when no key is configured, which is the signal
    for the caller to use the TF-IDF retriever instead of failing.
    """
    if not texts:
        return []
    if not available():
        return None
    try:
        with _client() as client:
            response = client.post(
                "/embeddings",
                json={"model": settings.embedding_model, "input": texts},
            )
            response.raise_for_status()
            payload = response.json()
        # Providers are not required to return in order; sort by index to be safe.
        rows = sorted(payload["data"], key=lambda d: d.get("index", 0))
        return [row["embedding"] for row in rows]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        log.warning("embedding call failed (%s) — falling back to TF-IDF", exc.__class__.__name__)
        return None


# ─────────────────────────────────────────────────────────────── phrasing ─────
def _numbers(text: str) -> list[str]:
    """Every number in the text, normalised to ASCII, order preserved."""
    return [m.group().translate(_FA_TO_EN).lstrip("0") or "0" for m in _DIGITS.finditer(text)]


def _facts_preserved(original: str, rewritten: str) -> tuple[bool, str]:
    """
    The guard. A rewrite is accepted only if it carries exactly the same
    multiset of numbers as the grounded text, and keeps the citation line.
    """
    before, after = sorted(_numbers(original)), sorted(_numbers(rewritten))
    if before != after:
        missing = [n for n in before if n not in after]
        invented = [n for n in after if n not in before]
        return False, f"numbers changed (missing={missing[:4]} invented={invented[:4]})"

    if "منبع" in original and "منبع" not in rewritten:
        return False, "citation line dropped"

    # The mirror case, and a real observed failure: told to preserve the source
    # line, gpt-4o-mini started appending a bare «— منبع» to routes that have no
    # source at all — inventory listings and score rankings. Harmless-looking,
    # but it is the model adding content that nothing grounds, which is exactly
    # what this function exists to stop.
    if "منبع" in rewritten and "منبع" not in original:
        return False, "invented a citation line where the source has none"

    if len(rewritten) > max(240, int(len(original) * 2.2)):
        return False, "rewrite far longer than the grounded text"

    if not rewritten.strip():
        return False, "empty rewrite"

    return True, ""


def phrase(grounded_text: str, question: str, route: str) -> Phrasing:
    """
    Optionally rewrite a grounded answer. Falls back silently and safely.

    Routes `db` and `db-empty` carry prices and availability, so they are the
    ones where a fabricated number would be most damaging — and they are exactly
    the ones the numeric guard protects hardest.
    """
    if not available():
        return Phrasing(grounded_text, "deterministic")

    try:
        with _client() as client:
            response = client.post(
                "/chat/completions",
                json={
                    "model": settings.chat_model,
                    "temperature": 0.2,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"سؤال مشتری: {question}\n"
                                f"مسیر پاسخ: {route}\n\n"
                                f"متن قطعی برای بازنویسی:\n{grounded_text}"
                            ),
                        },
                    ],
                },
            )
            response.raise_for_status()
            candidate = response.json()["choices"][0]["message"]["content"].strip()
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        log.warning("chat call failed (%s) — serving grounded text", exc.__class__.__name__)
        return Phrasing(grounded_text, "deterministic (error)")

    ok, why = _facts_preserved(grounded_text, candidate)
    if not ok:
        log.warning("rejected LLM rewrite for route=%s: %s", route, why)
        return Phrasing(grounded_text, "deterministic (rejected)")

    return Phrasing(candidate, "llm")


# ───────────────────────────────────────────────────────── connectivity check ──
def probe() -> dict[str, object]:
    """
    Used by scripts/check_key.py and the /api/health endpoint. Reports what the
    configured endpoint can actually do rather than what we assume it can.
    """
    result: dict[str, object] = {
        "base_url": settings.openai_base_url,
        "key_present": available(),
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "chat": "not tested",
        "embeddings": "not tested",
        "embedding_dim": None,
    }
    if not available():
        result["chat"] = result["embeddings"] = "skipped (no key)"
        return result

    try:
        with _client() as client:
            r = client.post(
                "/chat/completions",
                json={
                    "model": settings.chat_model,
                    "max_tokens": 5,
                    "messages": [{"role": "user", "content": "بگو: سلام"}],
                },
            )
            result["chat"] = "ok" if r.status_code == 200 else f"HTTP {r.status_code}: {r.text[:200]}"
    except httpx.HTTPError as exc:
        result["chat"] = f"{exc.__class__.__name__}: {exc}"

    try:
        with _client() as client:
            r = client.post(
                "/embeddings",
                json={"model": settings.embedding_model, "input": ["تست"]},
            )
            if r.status_code == 200:
                vector = r.json()["data"][0]["embedding"]
                result["embeddings"] = "ok"
                result["embedding_dim"] = len(vector)
            else:
                result["embeddings"] = f"HTTP {r.status_code}: {r.text[:200]}"
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        result["embeddings"] = f"{exc.__class__.__name__}: {exc}"

    return result

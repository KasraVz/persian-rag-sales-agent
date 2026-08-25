"""
The recommendation engine. Deterministic, tunable, and not an LLM.

Ask a language model "I have a dark room and a cat, what plant?" twice and you
can get two different answers, with no way to find out why either was given and
no way to nudge it. This module gives the same answer twice, shows its
arithmetic, and is retuned by editing `app/data/species.json`.

The division of labour with the LLM is strict: the model may *extract* what the
customer said they need. It never decides the ranking.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.text import fa_norm

DATA_FILE = Path(__file__).resolve().parent / "data" / "species.json"


@dataclass(frozen=True)
class Match:
    species: str
    score: float
    percent: int
    reasons: tuple[str, ...]


@lru_cache(maxsize=1)
def _data() -> dict:
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def species_names() -> list[str]:
    """Every species the shop has an opinion about — the entity list for the gate."""
    return list(_data()["species"].keys())


def criteria() -> dict[str, dict]:
    return {k: v for k, v in _data()["criteria"].items() if not k.startswith("_")}


def extract_prefs(text: str) -> dict[str, bool]:
    """
    Phrase matching against the criteria table. Crude, and honest about it.

    In the keyed configuration `language.extract_prefs_llm` can do this better,
    but the fallback has to work with no key, and a wrong extraction here is
    visible in the answer's grounding line rather than hidden in a prompt.
    """
    t = fa_norm(text)
    return {
        name: any(fa_norm(p) in t for p in spec["phrases"])
        for name, spec in criteria().items()
    }


def recommend(prefs: dict[str, bool], top: int = 3) -> list[Match]:
    """
    Score every species against the needs the customer actually expressed.

    Only expressed needs carry weight. Someone who said nothing about pets does
    not get pet-safe species promoted — that is the difference between a
    recommendation and a horoscope.
    """
    data = _data()
    crit = criteria()
    base_weights = data["weights"]

    active = {
        name: base_weights[spec["attribute"]]
        for name, spec in crit.items()
        if prefs.get(name)
    }
    if not active:
        return []

    total = sum(active.values())
    reasons_for = {name: crit[name]["label"] for name in active}

    matches: list[Match] = []
    for species, attrs in data["species"].items():
        score = 0.0
        hit: list[str] = []
        for need, weight in active.items():
            attribute = crit[need]["attribute"]
            contribution = weight * (attrs[attribute] / 5)
            score += contribution
            # Name the criterion only when this species genuinely scores well on
            # it, so the "why" under the answer is not boilerplate.
            if attrs[attribute] >= 4:
                hit.append(reasons_for[need])
        matches.append(
            Match(
                species=species,
                score=round(score, 2),
                percent=round(100 * score / total),
                reasons=tuple(hit),
            )
        )

    matches.sort(key=lambda m: (-m.score, m.species))
    return matches[:top]


def explain_weights() -> dict[str, float]:
    """Exposed so the panel can show the tuning without reading the file."""
    return dict(_data()["weights"])

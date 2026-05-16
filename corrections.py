from __future__ import annotations

import json
from dataclasses import dataclass, asdict

MAX_INJECTED = 5   # max corrections injected per row (archetype-filtered, most recent)


@dataclass
class Correction:
    timestamp: str
    company_name: str
    url: str
    summary_snippet: str           # first 200 chars of AI summary — context for rule synthesis later
    wrong_archetype_id: str
    wrong_archetype_label: str
    wrong_dim_1: str               # Sector Purity
    wrong_dim_2: str               # Business Model
    wrong_dim_3: str               # Corporate Independence
    wrong_fit: str
    correct_archetype_id: str
    correct_archetype_label: str
    correct_dim_1: str
    correct_dim_2: str
    correct_dim_3: str
    correct_fit: str
    note: str = ""


def build_corrections_block(corrections: list[Correction], current_archetype_id: str = "") -> str:
    """
    Build the few-shot correction block injected into the system prompt.

    Prefers corrections where the correct archetype matches the current company's archetype.
    Falls back to all corrections if none match. Caps at MAX_INJECTED most recent.
    """
    if not corrections:
        return ""

    # Archetype-filtered first, fallback to all
    filtered = [c for c in corrections if c.correct_archetype_id == current_archetype_id]
    pool = filtered if filtered else corrections
    injected = pool[-MAX_INJECTED:]

    lines = [
        "## Corrections from human review — apply these learnings to the current company\n",
        "The analyst has flagged the following past errors. Do not repeat them:\n",
    ]
    for c in injected:
        parts = [f"- {c.company_name}:"]
        if c.wrong_archetype_id != c.correct_archetype_id:
            parts.append(
                f"  archetype was {c.wrong_archetype_id} ({c.wrong_archetype_label}), "
                f"correct is {c.correct_archetype_id} ({c.correct_archetype_label})"
            )
        if c.wrong_dim_1 != c.correct_dim_1:
            parts.append(f"  Sector Purity: '{c.wrong_dim_1}' → '{c.correct_dim_1}'")
        if c.wrong_dim_2 != c.correct_dim_2:
            parts.append(f"  Business Model: '{c.wrong_dim_2}' → '{c.correct_dim_2}'")
        if c.wrong_dim_3 != c.correct_dim_3:
            parts.append(f"  Corporate Independence: '{c.wrong_dim_3}' → '{c.correct_dim_3}'")
        if c.wrong_fit != c.correct_fit:
            parts.append(f"  Target fit: '{c.wrong_fit}' → '{c.correct_fit}'")
        if c.note:
            parts.append(f"  Analyst note: {c.note}")
        lines.append("\n".join(parts))

    return "\n".join(lines)


def to_json(corrections: list[Correction]) -> str:
    return json.dumps([asdict(c) for c in corrections], indent=2, ensure_ascii=False)


def from_json(raw: str) -> list[Correction]:
    data = json.loads(raw)
    return [Correction(**d) for d in data]

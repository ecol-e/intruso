import json
from dataclasses import dataclass, field
from typing import Optional

import anthropic

from dimensions import Dimension, DIMENSIONS, build_system_prompt

MODEL = "claude-sonnet-4-6"


@dataclass
class DimensionResult:
    score: str
    evidence: str


@dataclass
class AnalysisResult:
    dimensions: dict[str, DimensionResult]
    summary_verdict: str       # Acceptable | Not Acceptable | Inconclusive
    match_rate: int            # 0-100
    mismatch_details: list[str]
    fit_verdict: str           # Match | Partial Match | No Match
    fit_reasoning: str
    scrape_method: str = "unknown"
    error: Optional[str] = None


def _unreachable_result(dimensions: list[Dimension]) -> AnalysisResult:
    return AnalysisResult(
        dimensions={d.id: DimensionResult("Unknown", "Website could not be reached") for d in dimensions},
        summary_verdict="Inconclusive",
        match_rate=0,
        mismatch_details=["Website was unreachable; no content to validate against"],
        fit_verdict="No Match",
        fit_reasoning="Website was unreachable; analysis could not be performed.",
        error="Website unreachable",
    )


def _parse_response(raw: str, dimensions: list[Dimension]) -> AnalysisResult:
    text = raw.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    data = json.loads(text)

    dims = {
        d.id: DimensionResult(
            score=data["dimensions"].get(d.id, {}).get("score", "Unknown"),
            evidence=data["dimensions"].get(d.id, {}).get("evidence", ""),
        )
        for d in dimensions
    }

    sv = data.get("summary_validation", {})
    tf = data.get("target_fit", {})

    return AnalysisResult(
        dimensions=dims,
        summary_verdict=sv.get("verdict", "Inconclusive"),
        match_rate=int(sv.get("match_rate", 0)),
        mismatch_details=sv.get("mismatch_details", []),
        fit_verdict=tf.get("verdict", "No Match"),
        fit_reasoning=tf.get("reasoning", ""),
    )


def analyse_row(
    page_text: str,
    ai_summary: str,
    target_profile: str,
    client: anthropic.Anthropic,
    dimensions: list[Dimension] = DIMENSIONS,
    system_prompt: Optional[str] = None,
    nace_description: str = "",
    main_activity: str = "",
    main_customers: str = "",
    independence_code: str = "",
    gruppo_yn: str = "",
) -> AnalysisResult:
    """
    Analyse a single company row. system_prompt should be pre-built once per run
    (via build_system_prompt) and reused across rows to benefit from prompt caching.

    CSV-sourced fields (nace_description, independence_code, gruppo_yn) are injected
    into the user message so Dimension 3 can use them directly without scraping.
    """
    if not page_text:
        return _unreachable_result(dimensions)

    if system_prompt is None:
        system_prompt = build_system_prompt(dimensions)

    csv_fields = "\n".join(filter(None, [
        f"- NACE industry: {nace_description}" if nace_description else "",
        f"- Main activity: {main_activity}" if main_activity else "",
        f"- Main customers: {main_customers}" if main_customers else "",
        f"- BvD Independence code: {independence_code}" if independence_code else "",
        f"- Part of a group (Gruppo Y/N): {gruppo_yn}" if gruppo_yn else "",
    ]))

    user_content = (
        f"## Target company profile\n{target_profile}\n\n"
        + (f"## CSV data fields\n{csv_fields}\n\n" if csv_fields else "")
        + f"## Website content\n{page_text}\n\n"
        f"## AI summary to validate (Full overview)\n{ai_summary}"
    )

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_content}],
    )

    raw = response.content[0].text
    try:
        return _parse_response(raw, dimensions)
    except (json.JSONDecodeError, KeyError) as exc:
        return AnalysisResult(
            dimensions={d.id: DimensionResult("Unknown", "") for d in dimensions},
            summary_verdict="Inconclusive",
            match_rate=0,
            mismatch_details=[],
            fit_verdict="No Match",
            fit_reasoning="",
            error=f"Failed to parse LLM response: {exc}",
        )

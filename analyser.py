import json
import time
from dataclasses import dataclass, field
from typing import Optional

from google import genai
from google.genai import types

from dimensions import Dimension, DIMENSIONS, build_system_prompt

MODEL = "gemini-3.1-flash-lite-preview"
FALLBACK_MODEL = "gemma-4-31b"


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
    model_used: str = ""
    error: Optional[str] = None
    raw_response: str = ""


def _error_result(
    dimensions: list[Dimension],
    model_used: str,
    error: str,
    raw: str = "",
) -> AnalysisResult:
    return AnalysisResult(
        dimensions={d.id: DimensionResult("Unknown", "") for d in dimensions},
        summary_verdict="Inconclusive",
        match_rate=0,
        mismatch_details=[],
        fit_verdict="No Match",
        fit_reasoning="",
        model_used=model_used,
        error=error,
        raw_response=raw,
    )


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
    client: genai.Client,
    dimensions: list[Dimension] = DIMENSIONS,
    system_prompt: Optional[str] = None,
    extra_fields: Optional[dict[str, str]] = None,
    langfuse_trace=None,
    langfuse_prompt=None,
) -> AnalysisResult:
    """
    Analyse a single company row.

    extra_fields is a dict of {column_name: value} drawn from any CSV columns the
    user selects; they are injected verbatim into the user message.
    langfuse_trace is an optional Langfuse trace object for observability.
    """
    if not page_text:
        return _unreachable_result(dimensions)

    if system_prompt is None:
        system_prompt = build_system_prompt(dimensions)

    csv_fields = "\n".join(
        f"- {k}: {v}" for k, v in (extra_fields or {}).items() if v
    )

    user_content = (
        f"## Target company profile\n{target_profile}\n\n"
        + (f"## CSV data fields\n{csv_fields}\n\n" if csv_fields else "")
        + f"## Website content\n{page_text}\n\n"
        f"## AI summary to validate (Full overview)\n{ai_summary}"
    )

    lf_input = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    def _call(model: str):
        resp = client.models.generate_content(
            model=model,
            contents=user_content,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=4096,
            ),
        )
        usage = None
        if resp.usage_metadata:
            usage = {
                "input": resp.usage_metadata.prompt_token_count,
                "output": resp.usage_metadata.candidates_token_count,
                "total": resp.usage_metadata.total_token_count,
            }
        return resp.text or "", usage

    def _call_with_backoff(model: str, attempt_label: str) -> tuple[str, Optional[str]]:
        """Try model up to 3 times with exponential backoff on rate limit errors."""
        for attempt in range(3):
            gen = langfuse_trace.start_generation(
                name=f"{attempt_label} (attempt {attempt + 1})",
                model=model,
                input=lf_input,
                prompt=langfuse_prompt,
            ) if langfuse_trace else None
            try:
                raw, usage = _call(model)
                if gen:
                    gen.update(output=raw or "(empty)", usage_details=usage)
                    gen.end()
                return raw, None
            except Exception as exc:
                msg = str(exc)
                if gen:
                    gen.update(output=f"ERROR: {msg}")
                    gen.end()
                is_rate_limit = "429" in msg or "quota" in msg.lower() or "rate" in msg.lower()
                if is_rate_limit and attempt < 2:
                    time.sleep(30 * (2 ** attempt))  # 30s, then 60s
                    continue
                return "", msg
        return "", "Max retries exceeded"

    raw, primary_error = _call_with_backoff(MODEL, "primary")
    model_used = MODEL

    if not raw:
        model_used = FALLBACK_MODEL
        raw, fallback_error = _call_with_backoff(FALLBACK_MODEL, "fallback")
        if not raw:
            return _error_result(
                dimensions, FALLBACK_MODEL,
                f"Primary ({MODEL}): {primary_error or 'empty'} | Fallback ({FALLBACK_MODEL}): {fallback_error or 'empty'}",
            )

    if not raw:
        return _error_result(
            dimensions, model_used,
            f"Both models returned empty. Primary error: {primary_error or 'none'}",
        )

    try:
        result = _parse_response(raw, dimensions)
        result.raw_response = raw
        result.model_used = model_used
        return result
    except (json.JSONDecodeError, KeyError) as exc:
        return _error_result(dimensions, model_used, f"Failed to parse LLM response: {exc}", raw)

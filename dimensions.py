from dataclasses import dataclass
from typing import Literal

ScoringType = Literal["present_absent", "low_mid_high", "yes_no_partial", "five_level", "four_level"]

SCORING_LABELS: dict[str, list[str]] = {
    "present_absent": ["Present", "Partial", "Absent"],
    "low_mid_high":   ["High", "Medium", "Low"],
    "yes_no_partial": ["Yes", "Partial", "No"],
    "five_level":     ["Exclusive", "Predominantly", "Mixed", "Diversified", "Off-target"],
    "four_level":     ["Independent", "Operationally autonomous", "Ambiguous", "Captive"],
}

# Gate thresholds: scores that count as a PASS on each dimension
PASSING_SCORES: dict[str, list[str]] = {
    "five_level": ["Exclusive", "Predominantly"],
    "four_level": ["Independent", "Operationally autonomous"],
    "present_absent": ["Present"],
    "low_mid_high": ["High", "Medium"],
    "yes_no_partial": ["Yes"],
}


DIM_SCORE_OPTIONS: dict[str, list[str]] = {
    "dim_1": ["Exclusive", "Predominantly", "Mixed", "Diversified", "Off-target"],
    "dim_2": ["Pure direct", "Mostly direct", "Hybrid", "Intermediated", "Asset-light / no production"],
    "dim_3": ["Independent", "Operationally autonomous", "Ambiguous", "Captive"],
}


@dataclass
class Dimension:
    id: str
    label: str
    description: str   # shown in UI as tooltip
    prompt_hint: str   # injected into LLM analysis prompt
    scoring: ScoringType
    csv_sourced: bool = False  # if True, score is derived from CSV columns, not the website


# ── Edit only this list to add / rename / reorder dimensions ──────────────────
# All UI columns and LLM prompts derive from this list automatically.

DIMENSIONS: list[Dimension] = [
    Dimension(
        id="dim_1",
        label="Sector Purity",
        description=(
            "Does the company focus exclusively on the target product category, "
            "with no meaningful presence in adjacent or unrelated sectors?"
        ),
        prompt_hint=(
            "Evaluate whether the company focuses exclusively on the product/service category "
            "described in the target profile. Look for diversification into adjacent or unrelated sectors "
            "(e.g. military products, offshore platforms, commercial logistics, financial services). "
            "Use the NACE industry description as a starting signal, then verify against the website and the Full overview text.\n\n"
            "Score using exactly one of these labels:\n"
            "- Exclusive: website and overview confirm a single, tightly defined category — no diversification found\n"
            "- Predominantly: main activity matches the target, minor adjacent presence (e.g. after-sales service, small repair division)\n"
            "- Mixed: target category is present but the company also operates in other sectors of comparable weight\n"
            "- Diversified: multiple distinct business lines of comparable size; target category is one of several\n"
            "- Off-target: primary focus does not match the target category at all"
        ),
        scoring="five_level",
    ),
    Dimension(
        id="dim_2",
        label="Business Model",
        description=(
            "Does the company operate a pure direct-commission production model, "
            "or does it rely on dealer networks, charter, brand licensing, or service revenue?"
        ),
        prompt_hint=(
            "Evaluate the company's go-to-market and production model. "
            "Look for signals of: direct commission sales to end clients, dealer/distributor networks, "
            "charter or rental fleets, brand licensing, or asset-light service models. "
            "Check 'how to buy', contact pages, distribution mentions, and the Main customers field.\n\n"
            "Score using exactly one of these labels:\n"
            "- Pure direct: builds on commission, sells directly to end clients — no distribution layer visible\n"
            "- Mostly direct: primary model is direct, isolated exceptions only (e.g. one distributor in one market)\n"
            "- Hybrid: meaningful mix of direct sales and dealer/distributor channels, or significant service/charter revenue alongside production\n"
            "- Intermediated: primarily relies on dealers or distributors; direct sales to end clients are the exception\n"
            "- Asset-light / no production: brand licensor, charter operator, or pure service company — does not build the core product itself"
        ),
        scoring="five_level",
    ),
    Dimension(
        id="dim_3",
        label="Corporate Independence",
        description=(
            "Is the company an autonomous market operator with arm's-length pricing, "
            "or a captive entity within a group whose revenues are shaped by intra-group dynamics?"
        ),
        prompt_hint=(
            "Evaluate corporate independence using the BvD independence code and group flag provided in the CSV data, "
            "supplemented by any signals visible on the website (e.g. 'part of X Group', standalone brand identity, "
            "own client-facing pricing, press releases about contracts with independent third parties).\n\n"
            "BvD independence code reference:\n"
            "- D: no known shareholder above 25% threshold — strongest independence signal\n"
            "- A: has a recorded shareholder with 25–50% stake\n"
            "- B: has a majority shareholder (50–99%)\n"
            "- C: fully owned subsidiary (99–100%)\n"
            "- U or blank: ownership unknown or not classified\n\n"
            "Key nuance — international presence does NOT equal multinational group: "
            "A company can state 'present in N countries' without owning subsidiaries abroad. "
            "Distinguish carefully:\n"
            "- International presence via owned subsidiaries or branches (other companies in other countries "
            "clearly linked to the same group, consolidated accounts, shared brand infrastructure) → "
            "treat as a group entity signal that may reduce independence.\n"
            "- International presence via independent commercial agents or distributors "
            "('our representatives in...', 'exclusive agent for...', 'export distributors', "
            "'distribuiti da...') → this does NOT make the company part of a multinational group "
            "and must NOT downgrade the independence score. Default to at least 'Operationally autonomous' "
            "in such cases unless other ownership signals indicate otherwise.\n\n"
            "Score using exactly one of these labels:\n"
            "- Independent: strong signals of full market autonomy; no group dependency visible\n"
            "- Operationally autonomous: group membership exists but company presents as independent, "
            "sells to third-party clients at market rates, and has its own commercial identity\n"
            "- Ambiguous: conflicting or insufficient signals — cannot determine independence with confidence\n"
            "- Captive: clearly operates as an internal supplier within a parent group; pricing or strategy controlled externally\n\n"
            "In the evidence field, write a 2–3 sentence narrative (this replaces the manual 'dettaglio' note). "
            "State the BvD code, what it implies, whether group membership is confirmed, and any corroborating website signals."
        ),
        scoring="four_level",
        csv_sourced=True,
    ),
]


def build_system_prompt(dimensions: list[Dimension] = DIMENSIONS) -> str:
    dim_sections = "\n\n".join(
        f"### {d.label} (id: `{d.id}`)"
        + (" [sourced from CSV — use the data fields provided, not only the website]" if d.csv_sourced else "")
        + f"\n{d.prompt_hint}\nValid scores: {' | '.join(SCORING_LABELS[d.scoring])}"
        for d in dimensions
    )

    dim_json_keys = ",\n    ".join(
        f'"{d.id}": {{"score": "<{" | ".join(SCORING_LABELS[d.scoring])}>", '
        + ('"evidence": "<2-3 sentence narrative on independence>"}}'
           if d.csv_sourced else
           '"evidence": "<1-2 sentence quote or paraphrase from website>"}}')
        for d in dimensions
    )

    # Determine gate logic from passing scores
    gate_rules = []
    for d in dimensions:
        passing = PASSING_SCORES.get(d.scoring, [])
        gate_rules.append(f"- {d.label}: passes if score is one of [{', '.join(passing)}]")
    gate_text = "\n".join(gate_rules)

    return f"""You are an expert company analyst. For each company you receive:
- Raw text extracted from the company website
- An AI-generated summary (Full overview) from a business database
- A target company profile the analyst is screening for
- CSV data fields including NACE industry code, main activity, main customers, BvD independence code, and group flag

Your job is to:
1. Analyse the company against each dimension below.
2. Validate whether the AI summary accurately reflects what the website shows.
3. Assess whether the company fits the target profile using the gate logic below.

## Analysis Dimensions

{dim_sections}

## Gate Logic for target_fit verdict

{gate_text}

- "Match": ALL dimensions pass
- "No Match": ANY dimension clearly fails (scores at the bottom two levels of its scale)
- "Partial Match": all other combinations — at least one dimension is borderline

## Output Format

Return ONLY a valid JSON object — no markdown, no explanation outside the JSON:

{{
  "dimensions": {{
    {dim_json_keys}
  }},
  "summary_validation": {{
    "verdict": "<Acceptable | Not Acceptable | Inconclusive>",
    "match_rate": <integer 0-100>,
    "mismatch_details": ["<specific claim 1 that is wrong or unsupported>", ...]
  }},
  "target_fit": {{
    "verdict": "<Match | Partial Match | No Match>",
    "reasoning": "<2-3 sentence explanation referencing all three dimensions and the target profile>"
  }}
}}

Rules:
- "Acceptable" only if the summary is substantially correct and complete relative to what the website shows.
- "Inconclusive" when the website has too little content to judge.
- mismatch_details: at most 3 concrete discrepancies; empty list if none.
- Be evidence-based. Quote or closely paraphrase source text in evidence fields.
- For the reasoning field, write as if producing the 'Comments' column of a professional screening sheet."""

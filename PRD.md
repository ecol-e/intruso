# Product Requirements Document — Intruso

**Version:** 0.2 (draft)
**Date:** 2026-05-01
**Status:** In progress — analysis dimensions pending lawyer input

---

## 1. Overview

Intruso is a Streamlit web application that helps a tax lawyer validate AI-generated company summaries stored in a CSV database. For each company, the tool visits the company website, analyses it against three configurable dimensions, cross-references the result with the AI summary already in the CSV, and produces a clear pass/fail verdict. A target company profile is entered by the user at the start of each session, allowing the tool to assess each company against that specific brief. A chat interface below the analysis panel lets the user ask natural-language questions about the dataset, answered via DuckDB queries grounded in the actual data.

---

## 2. Problem Statement

A tax lawyer maintains a database (CSV) of companies with AI-generated summaries. Before acting on this data, they need to:

1. **Verify accuracy** — confirm that the AI summary reflects what the company actually says about itself on its website.
2. **Assess fit** — determine whether the company matches a target company profile that may vary per analysis session.
3. **Query the data** — ask ad-hoc questions about the dataset without needing SQL or Excel skills.

Today this process is entirely manual: open URL, read website, read summary, compare, repeat. It is slow, inconsistent, and error-prone at scale.

---

## 3. Target User

| Attribute | Detail |
|---|---|
| Role | Tax lawyer |
| Technical level | Non-technical (no SQL, no code) |
| Primary task | Validate company summaries and assess company fit against a target profile |
| Working context | CSV export from an internal database, up to ~1 000 rows |
| Key need | Confidence in data quality without manual website research |

---

## 4. Goals

- Reduce the time to validate a company record from ~10 minutes (manual) to seconds (automated + AI).
- Give the user a clear, auditable verdict (acceptable / not acceptable) with supporting reasoning.
- Allow the target company profile to be defined fresh each session, without touching code.
- Allow natural-language querying of the dataset without any SQL knowledge.
- Be deployable on Streamlit Share with zero infrastructure management.

---

## 5. Non-Goals

- This is not a CRM or data entry tool — no editing of the source CSV.
- No user authentication or multi-user support in v1.
- No persistent storage — each session is stateless.
- No bulk export of chat history.

---

## 6. Feature Set

### 6.1 Session Setup Panel

Before any analysis can run, the user completes a one-time setup in a collapsible sidebar or top panel:

**a) Target Company Profile (required)**
A free-text area where the user describes the type of company they are looking for in this session. This text is injected verbatim into the LLM prompt for every row's fit assessment. Example:

> "I am looking for mid-size European manufacturing companies with revenues between €10M and €200M, operating in the industrial components sector, not listed on public stock exchanges."

- The field is pre-populated with the last entered value within the session.
- A character counter guides the user (recommended: 50–500 chars).
- Cannot run analysis without this field filled.

**b) Analysis Dimensions (required — currently placeholders)**
Three dimension slots, each with:
- A short **label** (e.g. "Dimension 1") — will be replaced with real names once the lawyer provides them.
- A **description** visible to the user explaining what is being checked.
- The exact scoring criteria are injected into the LLM analysis prompt.

The dimension definitions are stored in a single config file (`dimensions.py`) so they can be updated without touching UI code. Each dimension is a Python dataclass:

```python
@dataclass
class Dimension:
    id: str          # e.g. "dim_1"
    label: str       # shown in UI
    description: str # shown in UI as tooltip
    prompt_hint: str # injected into LLM prompt
    scoring: Literal["present_absent", "low_mid_high", "yes_no_partial"]
```

This makes adding, renaming, or reordering dimensions a one-file change with zero UI rework.

### 6.2 CSV Upload & Column Mapping

- User uploads a CSV file via drag-and-drop.
- App parses the CSV and displays a preview of the first 10 rows.
- User maps columns via dropdowns:
  - **Website URL column** (required)
  - **AI Summary column** (required)
  - **Company name column** (optional, used in results table display)
  - Additional metadata columns to include in the DuckDB table are included automatically.
- Validation: warn if URL column contains non-URL values or is >20 % empty.
- Dataset size note: designed for up to 1 000 rows; a warning is shown above that threshold.

### 6.3 Website Scraping

For each row, the tool fetches the company's homepage content.

**Scraping strategy (two-tier):**

| Tier | Method | When used |
|---|---|---|
| 1 — Fast | `httpx` + `BeautifulSoup` | Default; works for static and server-rendered sites |
| 2 — Fallback | Playwright (headless Chromium) | Triggered automatically when Tier 1 returns <200 words of visible text (likely a JS-rendered SPA) |

- Timeout per request: 15 seconds (Tier 1), 25 seconds (Tier 2).
- On timeout or HTTP error, row is marked **"Website unreachable"** — analysis dimensions set to `Unknown`, excluded from fit verdict.
- Rate-limit: 1-second delay between requests to avoid IP blocks.
- Session cache: if a URL has already been fetched in the current session, the cached content is reused.
- Extracted content is stripped to plain text (no HTML tags, no nav/footer boilerplate where detectable).

> **Note on Playwright on Streamlit Share:** Playwright requires a Chromium binary. This is supported on Streamlit Share via `packages.txt`. Architecture is designed so Tier 2 is an optional dependency — if Playwright is unavailable, the app degrades gracefully to Tier 1 only and shows a notice.

### 6.4 Website Analysis Engine

The fetched page text is sent to Claude with:
- The three dimension definitions (from `dimensions.py`)
- The target company profile (from session setup)
- The raw page text

Claude returns a structured JSON response for each dimension:

```json
{
  "dim_1": { "score": "Present", "evidence": "..." },
  "dim_2": { "score": "Partial", "evidence": "..." },
  "dim_3": { "score": "Absent", "evidence": "..." }
}
```

Implementation notes:
- Structured output enforced via Claude's JSON mode.
- The system prompt and dimension definitions are prompt-cached (Claude cache_control) so repeated calls across rows only re-send the per-row variable content.
- Page text is truncated to ~8 000 tokens if necessary, preserving the top of the page.

### 6.5 Summary Validation

The tool compares the website's dimension scores against the AI summary column for the same row.

Output per row:
- **Verdict**: `Acceptable` | `Not Acceptable` | `Inconclusive`
- **Mismatch details**: specific claims in the summary that contradict or are unsupported by the website findings (bullet list, max 3 items).
- **Match rate**: 0–100 % alignment score.

### 6.6 Target Company Fit Assessment

Using the same website analysis output and the session's target profile, Claude assesses fit.

Output per row:
- **Fit verdict**: `Match` | `Partial Match` | `No Match`
- **Fit reasoning**: 2–3 sentence explanation referencing the dimension findings and the target profile.

### 6.7 Results Table

The main panel displays a live-updating table, one row per company:

| Column | Description |
|---|---|
| Company name | From mapped metadata column |
| Website | Clickable link |
| Dimension 1 | Score badge + expandable evidence |
| Dimension 2 | Score badge + expandable evidence |
| Dimension 3 | Score badge + expandable evidence |
| Summary verdict | `Acceptable` / `Not Acceptable` / `Inconclusive` |
| Match rate | 0–100 % |
| Target fit | `Match` / `Partial Match` / `No Match` |
| Status | Pending / Processing / Done / Error |

- Rows colour-coded: green (Acceptable + Match), amber (Partial/Inconclusive), red (Not Acceptable or No Match).
- Filters above the table: by verdict, by fit, by status.
- Click any row to expand a detail panel: full evidence per dimension, mismatch details, fit reasoning.
- **Download enriched CSV** button: exports the table including all analysis columns.

### 6.8 Run Controls

- **"Run All"** button — analyse all rows in the loaded CSV.
- **"Run Selected"** button — analyse only checked rows (checkbox column in table).
- Progress bar: `X / N rows complete — estimated Y seconds remaining`.
- Each row gets a status indicator updated in real time.
- **Stop** button cancels an in-progress run without losing already-completed rows.

### 6.9 DuckDB Chat Interface

A chat panel below the results table. Once a CSV is loaded, the full dataset (including analysis result columns once populated) is queryable.

**How it works:**
1. CSV is loaded into a Pandas DataFrame and registered as a DuckDB in-memory relation named `companies`.
2. After analysis runs, the result columns (dimension scores, verdicts, fit) are merged into the same relation.
3. User types a natural-language question.
4. Claude translates the question into a DuckDB SQL `SELECT` query, using the column schema as context.
5. Query is executed; result is displayed as a formatted answer + supporting data table or number.

**Example interactions:**
- "How many companies passed validation?" → `SELECT COUNT(*) FROM companies WHERE verdict = 'Acceptable'`
- "Which companies are a match but have an inconclusive summary?" → filtered table
- "Top 5 companies by Dimension 2 score" → ranked list

**Guardrails:**
- Only `SELECT` statements are allowed; any other statement is rejected before execution.
- Failed queries surface the error with a "try rephrasing" prompt.
- SQL used for each answer is shown in a collapsed expander for transparency.

---

## 7. User Flow

```
SESSION START
│
├─ 1. Enter target company profile (free text)
│
├─ 2. Upload CSV → preview
│
├─ 3. Map columns (URL, AI summary, company name)
│
├─ 4. Click "Run All" or select rows → "Run Selected"
│      │
│      ├─ For each row:
│      │    ├─ Fetch website (Tier 1, fallback Tier 2)
│      │    ├─ Analyse against 3 dimensions
│      │    ├─ Validate summary
│      │    └─ Assess target fit
│      │
│      └─ Results table updates live
│
├─ 5. Review results — filter, expand rows, read evidence
│
├─ 6. Download enriched CSV (optional)
│
└─ 7. Ask questions in chat panel → grounded answers
```

---

## 8. UI Layout (Streamlit)

```
┌─────────────────────────────────────────────────────────────┐
│  Intruso — Company Validation Tool                          │
├────────────────────────┬────────────────────────────────────┤
│  SIDEBAR               │  MAIN PANEL                        │
│                        │                                    │
│  Target Profile        │  [Upload CSV]                      │
│  ┌──────────────────┐  │  Column mapping:                   │
│  │ Free text area   │  │  URL col ▼  Summary col ▼          │
│  │ (required)       │  │  Name col ▼                        │
│  └──────────────────┘  │                                    │
│                        │  [Run All]  [Run Selected]  [Stop] │
│  Dimension config      │  Progress: ████████░░  18/25       │
│  (labels + tooltips)   │                                    │
│                        │  ┌──────────────────────────────┐  │
│                        │  │  RESULTS TABLE               │  │
│                        │  │  (live-updating, filterable) │  │
│                        │  └──────────────────────────────┘  │
│                        │                                    │
│                        │  [Download Enriched CSV]           │
│                        │                                    │
│                        ├────────────────────────────────────┤
│                        │  CHAT WITH YOUR DATA               │
│                        │                                    │
│                        │  Agent: Ready. Ask me anything     │
│                        │  about the loaded dataset.         │
│                        │                                    │
│                        │  You: How many companies matched?  │
│                        │  Agent: 11 out of 25. [SQL ▼]      │
│                        │                                    │
│                        │  [ Type a question...        ▶ ]   │
└────────────────────────┴────────────────────────────────────┘
```

---

## 9. Technical Architecture

### Stack

| Layer | Technology | Reason |
|---|---|---|
| Frontend & app | Streamlit | Fast to build, zero-infra deploy |
| LLM | Claude API (`claude-sonnet-4-6`) | Structured output, prompt caching |
| Web scraping (Tier 1) | `httpx` + `BeautifulSoup4` | Lightweight, no binary deps |
| Web scraping (Tier 2) | `playwright` (optional) | JS-rendered SPA fallback |
| In-memory DB | DuckDB | SQL on DataFrames, no server |
| Data handling | Pandas | CSV parsing, DataFrame ops |
| Deployment | Streamlit Community Cloud | Free tier, secrets management |

### Key Design Decisions

- **Dimension config in one file**: `dimensions.py` holds all dimension definitions as dataclasses. Adding or changing a dimension requires editing only that file — UI, prompts, and results table all derive from it dynamically.

- **Target profile is runtime input**: injected into prompts each session. No code change needed when the lawyer switches to a different type of company to look for.

- **Two-tier scraping with graceful degradation**: Playwright is an optional dependency. If unavailable (or disabled), Tier 1 runs alone and rows that return thin content are flagged rather than crashing.

- **Prompt caching**: Claude's `cache_control` is applied to the system prompt block (which includes dimension definitions). Across a 25-row run this can cut ~70 % of input token cost.

- **DuckDB relation merges live**: the base CSV and the analysis result columns share the same DuckDB relation, updated as rows complete. Chat queries always reflect the latest state.

- **Stateless session**: everything in `st.session_state`; nothing written to disk. Safe for Streamlit Share's ephemeral filesystem.

### File Structure

```
intruso/
├── app.py                  # Streamlit entry point
├── dimensions.py           # Dimension definitions (dataclasses)
├── scraper.py              # Tier 1 + Tier 2 fetching logic
├── analyser.py             # LLM calls: analysis, validation, fit
├── chat.py                 # DuckDB + LLM chat logic
├── requirements.txt
├── packages.txt            # System deps for Streamlit Share (Chromium)
└── .streamlit/
    └── secrets.toml        # ANTHROPIC_API_KEY
```

### Environment Variables

```toml
# .streamlit/secrets.toml
ANTHROPIC_API_KEY = "sk-..."
```

---

## 10. Open Questions

| # | Question | Owner | Status |
|---|---|---|---|
| 1 | **What are the three analysis dimensions?** Labels, descriptions, scoring criteria. | Lawyer / Edoardo | **Pending** — to be added to `dimensions.py` before launch |
| 2 | **SPA fallback scope**: include Playwright in v1 or defer? Sample URLs needed to assess prevalence. | Edoardo | Pending — user to provide a sample CSV |
| 3 | Should the Notes column in the results table be user-editable in the UI? | Edoardo | Pending |
| 4 | Is there a per-run API cost budget to design against? | Edoardo | Pending |

---

## 11. Out of Scope for v1

- User login / access control
- Persisting sessions or results across browser closes
- Scheduling / batch runs
- Email or notification delivery
- Multi-language UI
- Integration with external systems (CRM, legal databases)
- Editing the source CSV within the app

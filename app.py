import io
import time

import pandas as pd
from google import genai
import streamlit as st

try:
    from langfuse import Langfuse as _Langfuse
    from langfuse.types import TraceContext as _TraceContext
    _LANGFUSE_AVAILABLE = True
except ImportError:
    _LANGFUSE_AVAILABLE = False

from analyser import AnalysisResult, analyse_row
from archetypes import ARCHETYPES
from chat import DuckDBChat
from corrections import Correction, from_json, to_json
from dimensions import DIMENSIONS, DIM_SCORE_OPTIONS, SCORING_LABELS, build_system_prompt
from scraper import fetch_page

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Intruso",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state defaults ─────────────────────────────────────────────────────

_DEFAULTS: dict = {
    "df": None,
    "url_col": None,
    "summary_col": None,
    "name_col": None,
    "extra_cols": [],
    "results": {},           # {row_index: AnalysisResult}
    "overrides": {},         # {row_index: Correction}  — human corrections
    "corrections": [],       # list[Correction] — injected into future LLM calls
    "chat_db": None,
    "chat_history": [],
    "running": False,
    "target_profile": "",
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── Helpers ────────────────────────────────────────────────────────────────────

_VERDICT_ICONS = {
    "Acceptable":     "✅",
    "Not Acceptable": "❌",
    "Inconclusive":   "⚠️",
}
_FIT_ICONS = {
    "Match":         "🎯",
    "Partial Match": "◑",
    "No Match":      "✗",
}
_SCORE_ICONS = {
    # present_absent
    "Present": "✅",
    "Partial": "◑",
    "Absent":  "❌",
    # low_mid_high
    "High":    "✅",
    "Medium":  "◑",
    "Low":     "❌",
    # yes_no_partial
    "Yes":     "✅",
    "No":      "❌",
    # five_level (D1, D2)
    "Exclusive":               "✅",
    "Predominantly":           "🟢",
    "Mixed":                   "🟡",
    "Diversified":             "🟠",
    "Off-target":              "❌",
    "Pure direct":             "✅",
    "Mostly direct":           "🟢",
    "Hybrid":                  "🟡",
    "Intermediated":           "🟠",
    "Asset-light / no production": "❌",
    # four_level (D3)
    "Independent":             "✅",
    "Operationally autonomous":"🟢",
    "Ambiguous":               "🟡",
    "Captive":                 "❌",
    # fallback
    "Unknown": "—",
}


def _badge(icon_map: dict, value: str) -> str:
    icon = icon_map.get(value, "")
    return f"{icon} {value}" if icon else value


def _get_client() -> genai.Client:
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def _get_langfuse():
    if not _LANGFUSE_AVAILABLE:
        return None, "langfuse package not installed"
    pk = st.secrets.get("LANGFUSE_PUBLIC_KEY", "")
    sk = st.secrets.get("LANGFUSE_SECRET_KEY", "")
    if not pk or not sk:
        return None, "keys missing in secrets.toml"
    try:
        host = st.secrets.get("LANGFUSE_HOST", st.secrets.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"))
        lf = _Langfuse(public_key=pk, secret_key=sk, host=host)
        ok = lf.auth_check()
        if not ok:
            return None, f"auth_check failed (wrong keys or host={host}?)"
        return lf, None
    except Exception as exc:
        return None, str(exc)


def _build_display_df(df: pd.DataFrame, results: dict) -> pd.DataFrame:
    rows = []
    name_col = st.session_state.name_col
    url_col = st.session_state.url_col

    for i, (idx, row) in enumerate(df.iterrows()):
        name = str(row[name_col]) if name_col else f"Row {i + 1}"
        url = str(row[url_col]) if url_col else ""
        result: AnalysisResult | None = results.get(idx)

        r: dict = {"Company": name, "Website": url}

        if result is None:
            r["Status"] = "⏳ Pending"
            r["Archetype"] = "—"
            r["Score"] = "—"
            for dim in DIMENSIONS:
                r[dim.label] = "—"
            r["Summary Verdict"] = "—"
            r["Match %"] = "—"
            r["Target Fit"] = "—"

        elif result.error == "Website unreachable":
            r["Status"] = "🔴 Unreachable"
            r["Archetype"] = "—"
            r["Score"] = "—"
            for dim in DIMENSIONS:
                r[dim.label] = "—"
            r["Summary Verdict"] = "⚠️ Inconclusive"
            r["Match %"] = "—"
            r["Target Fit"] = "✗ No Match"

        else:
            override: Correction | None = st.session_state.overrides.get(idx)
            r["Status"] = "✏️ Overridden" if override else "✅ Done"
            if result.archetype:
                conf_icon = {"high": "●", "medium": "◑", "low": "○"}.get(result.archetype.confidence, "")
                arch_id = override.correct_archetype_id if override else result.archetype.archetype_id
                r["Archetype"] = f"{arch_id} {conf_icon}"
            else:
                r["Archetype"] = "—"
            r["Score"] = f"{result.weighted_score}%" if result.weighted_score is not None else "—"
            for dim in DIMENSIONS:
                if override:
                    score = getattr(override, f"correct_{dim.id}", None) or (result.dimensions.get(dim.id) or type("", (), {"score": "Unknown"})()).score
                else:
                    dr = result.dimensions.get(dim.id)
                    score = dr.score if dr else "Unknown"
                r[dim.label] = _badge(_SCORE_ICONS, score)  # type: ignore[arg-type]
            r["Summary Verdict"] = _badge(_VERDICT_ICONS, result.summary_verdict)
            r["Match %"] = f"{result.match_rate}%"
            fit = override.correct_fit if override else result.fit_verdict
            r["Target Fit"] = _badge(_FIT_ICONS, fit)

        rows.append(r)

    return pd.DataFrame(rows)


def _build_export_df(df: pd.DataFrame, results: dict) -> pd.DataFrame:
    """Full CSV export with evidence and reasoning columns."""
    rows = []
    name_col = st.session_state.name_col
    url_col = st.session_state.url_col

    for i, (idx, row) in enumerate(df.iterrows()):
        r = dict(row)
        result: AnalysisResult | None = results.get(idx)

        if result is None:
            r["archetype_id"] = ""
            r["archetype_label"] = ""
            r["archetype_confidence"] = ""
            r["archetype_reasoning"] = ""
            r["weighted_score"] = ""
            for dim in DIMENSIONS:
                r[f"{dim.label}_score"] = ""
                r[f"{dim.label}_evidence"] = ""
            r["summary_verdict"] = ""
            r["match_rate"] = ""
            r["mismatch_details"] = ""
            r["fit_verdict"] = ""
            r["fit_reasoning"] = ""
            r["human_archetype"] = ""
            r["human_dim_1"] = ""
            r["human_dim_2"] = ""
            r["human_dim_3"] = ""
            r["human_fit"] = ""
            r["human_note"] = ""
        else:
            arch = result.archetype
            arch = result.archetype
            override = st.session_state.overrides.get(idx)
            r["archetype_id"] = arch.archetype_id if arch else ""
            r["archetype_label"] = arch.archetype_label if arch else ""
            r["archetype_confidence"] = arch.confidence if arch else ""
            r["archetype_reasoning"] = arch.reasoning if arch else ""
            r["weighted_score"] = result.weighted_score if result.weighted_score is not None else ""
            for dim in DIMENSIONS:
                dr = result.dimensions.get(dim.id)
                r[f"{dim.label}_score"] = dr.score if dr else ""
                r[f"{dim.label}_evidence"] = dr.evidence if dr else ""
            r["summary_verdict"] = result.summary_verdict
            r["match_rate"] = result.match_rate
            r["mismatch_details"] = " | ".join(result.mismatch_details)
            r["fit_verdict"] = result.fit_verdict
            r["fit_reasoning"] = result.fit_reasoning
            # Human override columns
            r["human_archetype"] = override.correct_archetype_id if override else ""
            r["human_dim_1"] = override.correct_dim_1 if override else ""
            r["human_dim_2"] = override.correct_dim_2 if override else ""
            r["human_dim_3"] = override.correct_dim_3 if override else ""
            r["human_fit"] = override.correct_fit if override else ""
            r["human_note"] = override.note if override else ""

        rows.append(r)

    return pd.DataFrame(rows)


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Session Setup")

    st.session_state.target_profile = st.text_area(
        "Target company profile ✱",
        value=st.session_state.target_profile,
        height=180,
        placeholder=(
            "Describe the type of company you are looking for, e.g.:\n\n"
            "Mid-size European manufacturing companies with revenues between "
            "€10M–€200M, operating in industrial components, not publicly listed."
        ),
        help="Required. This is injected into every analysis to assess whether the company fits your brief.",
    )

    char_count = len(st.session_state.target_profile)
    if char_count == 0:
        st.caption("0 / 500 chars — required before running")
    elif char_count < 50:
        st.caption(f"⚠️ {char_count} / 500 chars — add more detail for best results")
    else:
        st.caption(f"✅ {char_count} chars")

    st.divider()
    _lf_check, _lf_check_err = _get_langfuse()
    if _lf_check:
        st.success("Langfuse connected")
        _lf_check.flush()
    elif _lf_check_err:
        st.warning(f"Langfuse: {_lf_check_err}")

    st.divider()
    st.subheader("Corrections")
    uploaded_corrections = st.file_uploader(
        "Load past corrections (JSON)",
        type=["json"],
        key="corrections_upload",
        help="Upload a corrections file saved from a previous session to pre-load them as learning examples.",
    )
    if uploaded_corrections is not None:
        try:
            loaded = from_json(uploaded_corrections.read().decode("utf-8"))
            # Merge: deduplicate by (company_name, url), keep latest
            existing_keys = {(c.company_name, c.url) for c in st.session_state.corrections}
            new_ones = [c for c in loaded if (c.company_name, c.url) not in existing_keys]
            st.session_state.corrections = st.session_state.corrections + new_ones
            st.success(f"Loaded {len(loaded)} corrections ({len(new_ones)} new).")
        except Exception as exc:
            st.error(f"Could not parse corrections file: {exc}")

    n_corr = len(st.session_state.corrections)
    if n_corr:
        st.caption(f"{n_corr} correction{'s' if n_corr != 1 else ''} loaded — injected into analysis prompt")
        st.download_button(
            f"Download corrections ({n_corr})",
            data=to_json(st.session_state.corrections),
            file_name="intruso_corrections.json",
            mime="application/json",
        )
    else:
        st.caption("No corrections yet. Flag incorrect verdicts in the results panel.")

    st.divider()
    st.subheader("Analysis Dimensions")
    for dim in DIMENSIONS:
        with st.expander(dim.label):
            st.caption(dim.description)
            scores = " · ".join(SCORING_LABELS[dim.scoring])
            st.caption(f"Scoring: {scores}")

    st.divider()
    st.subheader("Archetype Legend")
    st.caption(
        "Each company is classified into a TP archetype before analysis. "
        "The archetype determines pillar weights and archetype-specific scoring signals."
    )

    _ARCHETYPE_GROUPS = [
        ("Manufacturing", ["M1", "M2", "M3", "M4"]),
        ("Distribution",  ["D1", "D2", "D3", "D4", "D5", "D6"]),
        ("Services",      ["S1", "S2", "S3", "S4"]),
        ("Reference",     ["P1"]),
    ]
    for group_label, ids in _ARCHETYPE_GROUPS:
        with st.expander(group_label):
            for aid in ids:
                a = ARCHETYPES[aid]
                weights = (
                    f"P {a.products_weight}% · F {a.functions_weight}% · I {a.independence_weight}%"
                    if not a.reference_only else "reference only — non-comparable"
                )
                st.markdown(f"**{a.id}** — {a.label}  \n`{weights}`")
                st.caption(a.definition)
                st.divider()


# ── Main ───────────────────────────────────────────────────────────────────────

st.title("🔍 Intruso — Company Validation Tool")
st.caption(
    "Upload your CSV, run the AI analysis, then ask questions about your data in plain English."
)

def _read_csv_robust(uploaded) -> pd.DataFrame:
    raw = io.BytesIO(uploaded.read())
    for sep in [",", ";", "\t"]:
        raw.seek(0)
        try:
            df = pd.read_csv(raw, sep=sep, encoding="utf-8-sig")
            if len(df.columns) > 3:
                return df
        except Exception:
            continue
    raw.seek(0)
    return pd.read_csv(raw, encoding="utf-8-sig")


# ── Step 1: Upload ─────────────────────────────────────────────────────────────

st.header("1 · Upload data")

uploaded = st.file_uploader(
    "Drag and drop your CSV file here",
    type=["csv"],
    label_visibility="collapsed",
)

if uploaded is not None:
    df_new = _read_csv_robust(uploaded)
    df_new.columns = [" ".join(c.split()) for c in df_new.columns]
    # Reset on new file
    if (
        st.session_state.df is None
        or list(df_new.columns) != list(st.session_state.df.columns)
        or len(df_new) != len(st.session_state.df)
    ):
        st.session_state.df = df_new
        st.session_state.results = {}
        st.session_state.chat_history = []
        chat_db = DuckDBChat()
        chat_db.load(df_new)
        st.session_state.chat_db = chat_db

    df = st.session_state.df
    st.success(f"Loaded **{len(df):,} rows** · **{len(df.columns)} columns**")

    with st.expander("Preview (first 5 rows)"):
        st.dataframe(df.head(), use_container_width=True)
        st.caption("Detected columns: " + " · ".join(df.columns.tolist()))

# ── Step 2: Map columns ────────────────────────────────────────────────────────

if st.session_state.df is not None:
    df = st.session_state.df
    cols = df.columns.tolist()

    st.header("2 · Map columns")

    _DEFAULTS = {
        "url_col":     "Website address",
        "summary_col": "Full overview",
        "name_col":    "Company name Latin alphabet",
    }

    def _auto_or_select(label, default_col, options, help="", allow_none=False):
        if default_col in options:
            st.success(f"**{label}** → `{default_col}` (auto-detected)")
            return default_col
        opts = (["(none)"] + options) if allow_none else options
        return st.selectbox(label, options=opts, help=help)

    c1, c2, c3 = st.columns(3)
    with c1:
        url_col = _auto_or_select(
            "Website URL column ✱", _DEFAULTS["url_col"], cols,
            help="Column containing the company website URL",
        )
    with c2:
        summary_col = _auto_or_select(
            "AI summary column ✱", _DEFAULTS["summary_col"], cols,
            help="Column containing the AI-generated company summary to validate",
        )
    with c3:
        name_col_raw = _auto_or_select(
            "Company name column", _DEFAULTS["name_col"], cols,
            help="Optional — used to label rows in the results table",
            allow_none=True,
        )

    extra_cols = st.multiselect(
        "Extra context columns (injected into the analysis prompt)",
        options=cols,
        help="Select any CSV columns you want the model to see as additional context. "
             "All selected columns are passed verbatim — pick what's meaningful for your analysis.",
    )

    def _opt(v: str) -> str | None:
        return None if v == "(none)" else v

    st.session_state.url_col = url_col
    st.session_state.summary_col = summary_col
    st.session_state.name_col = _opt(name_col_raw)
    st.session_state.extra_cols = extra_cols

    # ── Step 3: Run ────────────────────────────────────────────────────────────

    st.header("3 · Run analysis")

    profile_ok = len(st.session_state.target_profile.strip()) >= 20
    if not profile_ok:
        st.warning("Fill in the **Target company profile** in the sidebar before running.")

    def _is_retryable(idx) -> bool:
        r = st.session_state.results.get(idx)
        return r is not None and r.error not in (None, "Website unreachable")

    pending_indices = [
        idx for idx in df.index
        if idx not in st.session_state.results or _is_retryable(idx)
    ]
    has_partial = bool(st.session_state.results) and len(pending_indices) < len(df)

    btn_col, reset_col = st.columns([4, 1])
    with btn_col:
        run_label = "▶  Resume / retry remaining" if has_partial else "▶  Run all rows"
        run_btn = st.button(
            run_label,
            type="primary",
            disabled=not profile_ok or st.session_state.running or not pending_indices,
        )
    with reset_col:
        reset_btn = st.button(
            "↺  Reset",
            disabled=st.session_state.running,
            help="Clear all cached results and start over",
        )

    if reset_btn:
        st.session_state.results = {}
        st.rerun()

    if run_btn:
        st.session_state.running = True
        n = len(pending_indices)
        done = 0

        progress_bar = st.progress(0, text="Starting…")
        status_text = st.empty()
        results_container = st.empty()
        errors_container = st.empty()

        try:
            client = _get_client()
            lf, _lf_err = _get_langfuse()
            system_prompt = build_system_prompt(DIMENSIONS)
            lf_prompt = None
            if lf:
                try:
                    lf.create_prompt(
                        name="intruso-analysis-system",
                        prompt=system_prompt,
                        labels=["production"],
                    )
                    lf_prompt = lf.get_prompt("intruso-analysis-system")
                except Exception:
                    pass
            live_errors: list[tuple[str, str, str]] = []

            for i, (idx, row) in enumerate(df.iterrows()):
                if idx not in pending_indices:
                    continue
                company_label = (
                    str(row[st.session_state.name_col])
                    if st.session_state.name_col
                    else f"Row {i + 1}"
                )
                status_text.caption(f"Analysing **{company_label}** ({done + 1} / {n})…")
                progress_bar.progress(done / n if n else 1)

                url = str(row[url_col])

                # Root span = one trace per row
                root_span = lf.start_span(
                    name=company_label,
                    input={"url": url, "row": int(idx)},
                    metadata={"url": url, "row": int(idx)},
                ) if lf else None

                # Tool: web scraping
                fetch_tool = root_span.start_observation(
                    name="fetch-page",
                    as_type="tool",
                    input={"url": url},
                ) if root_span else None
                page_text, method = fetch_page(url)
                if fetch_tool:
                    fetch_tool.update(
                        output={"method": method, "chars": len(page_text), "words": len(page_text.split())},
                    )
                    fetch_tool.end()

                extra_fields = {
                    col: str(row[col])
                    for col in st.session_state.get("extra_cols", [])
                    if col in row.index and str(row[col]).strip()
                }

                # Span: model analysis (wraps all generation attempts)
                analyse_span = root_span.start_span(
                    name="analyse",
                    input={"url": url, "ai_summary": str(row[summary_col])[:500]},
                ) if root_span else None

                result = analyse_row(
                    page_text=page_text,
                    ai_summary=str(row[summary_col]),
                    target_profile=st.session_state.target_profile,
                    client=client,
                    dimensions=DIMENSIONS,
                    extra_fields=extra_fields,
                    system_prompt=system_prompt,
                    corrections=st.session_state.corrections,
                    langfuse_trace=analyse_span,
                    langfuse_prompt=lf_prompt,
                )
                result.scrape_method = method

                if analyse_span:
                    analyse_span.update(
                        output={
                            "fit_verdict": result.fit_verdict,
                            "match_rate": result.match_rate,
                            "summary_verdict": result.summary_verdict,
                            "error": result.error,
                        },
                    )
                    analyse_span.end()

                if root_span:
                    root_span.update(output={"fit_verdict": result.fit_verdict, "match_rate": result.match_rate})
                    root_span.end()

                st.session_state.results[idx] = result
                done += 1

                if result.error and result.error != "Website unreachable":
                    live_errors.append((company_label, result.error, result.raw_response))

                if done % 5 == 0 or done == n:
                    with results_container.container():
                        st.dataframe(
                            _build_display_df(df, st.session_state.results),
                            use_container_width=True,
                            hide_index=True,
                        )

                if live_errors:
                    with errors_container.container():
                        st.warning(f"⚠ {len(live_errors)} error(s) so far — will be retried on Resume")
                        for lbl, err, raw in live_errors:
                            st.caption(f"**{lbl}**: `{err}` | raw: {raw[:120] or '(empty)'}")

                time.sleep(5)  # stay well under the 15 RPM limit

            if lf:
                lf.flush()
            progress_bar.progress(1.0, text="Analysis complete!")
            status_text.empty()

            # Update DuckDB with result columns
            export_df = _build_export_df(df, st.session_state.results)
            result_cols = [c for c in export_df.columns if c not in df.columns]
            if result_cols:
                st.session_state.chat_db.merge_results(export_df[result_cols])

        except Exception as exc:
            st.error(f"Analysis stopped: {exc}")
        finally:
            st.session_state.running = False

    # ── Step 4: Results ────────────────────────────────────────────────────────

    if st.session_state.results:
        st.header("4 · Results")

        # Unreachable breakdown
        unreachable = [
            (i, idx, row, st.session_state.results[idx])
            for i, (idx, row) in enumerate(df.iterrows())
            if (r := st.session_state.results.get(idx)) and r.error == "Website unreachable"
        ]
        if unreachable:
            from collections import Counter
            reason_counts = Counter(r.scrape_method for *_, r in unreachable)
            with st.expander(f"🌐 {len(unreachable)} unreachable websites — breakdown by reason"):
                for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
                    st.markdown(f"**`{reason}`** — {count} site(s)")
                st.divider()
                for i, idx, row, r in unreachable:
                    label = str(row[st.session_state.name_col]) if st.session_state.name_col else f"Row {i + 1}"
                    st.caption(f"{label} · `{r.scrape_method}`")

        # API errors summary
        error_rows = [
            (i, idx, row)
            for i, (idx, row) in enumerate(df.iterrows())
            if (r := st.session_state.results.get(idx)) and r.error and r.error != "Website unreachable"
        ]
        if error_rows:
            with st.expander(f"⚠ {len(error_rows)} rows with API errors (will be retried on Resume)"):
                for i, idx, row in error_rows:
                    label = str(row[st.session_state.name_col]) if st.session_state.name_col else f"Row {i + 1}"
                    r = st.session_state.results[idx]
                    st.markdown(f"**{label}** — `{r.error}`")

        # Row detail expanders
        with st.expander("Row details — evidence & reasoning"):
            for i, (idx, row) in enumerate(df.iterrows()):
                result: AnalysisResult | None = st.session_state.results.get(idx)
                if result is None or result.error == "Website unreachable":
                    continue
                company_label = (
                    str(row[st.session_state.name_col])
                    if st.session_state.name_col
                    else f"Row {i + 1}"
                )
                st.subheader(company_label)

                # Archetype banner
                if result.archetype:
                    conf_label = result.archetype.confidence.capitalize()
                    archetype_text = (
                        f"**{result.archetype.archetype_id} — {result.archetype.archetype_label}** "
                        f"(confidence: {conf_label})"
                    )
                    if result.archetype.archetype and result.archetype.archetype.reference_only:
                        st.error(f"P1 counter-pattern flagged — non-comparable: {result.archetype.reasoning}")
                    else:
                        score_text = f" · Weighted score: **{result.weighted_score}%**" if result.weighted_score is not None else ""
                        st.info(f"{archetype_text}{score_text}\n\n{result.archetype.reasoning}")

                dcols = st.columns(len(DIMENSIONS))
                for j, dim in enumerate(DIMENSIONS):
                    dr = result.dimensions.get(dim.id)
                    with dcols[j]:
                        score = dr.score if dr else "Unknown"
                        st.metric(dim.label, _badge(_SCORE_ICONS, score))  # type: ignore[arg-type]
                        if dr and dr.evidence:
                            st.caption(dr.evidence)

                st.markdown(
                    f"**Summary verdict:** {_badge(_VERDICT_ICONS, result.summary_verdict)}  "
                    f"&nbsp; **Match rate:** {result.match_rate}%"
                )
                if result.mismatch_details:
                    st.markdown("**Mismatches:**")
                    for m in result.mismatch_details:
                        st.markdown(f"- {m}")

                st.markdown(
                    f"**Target fit:** {_badge(_FIT_ICONS, result.fit_verdict)}  \n"
                    f"{result.fit_reasoning}"
                )

                # ── Override form ──────────────────────────────────────────
                existing_override: Correction | None = st.session_state.overrides.get(idx)
                if existing_override:
                    st.success(
                        f"Overridden by analyst · "
                        f"{existing_override.correct_archetype_id} · "
                        f"fit: {existing_override.correct_fit}"
                        + (f' · \"{existing_override.note}\"' if existing_override.note else "")
                    )
                    if st.button("Edit override", key=f"edit_override_{idx}"):
                        st.session_state[f"override_open_{idx}"] = True

                if not existing_override:
                    if st.button("Flag as incorrect ✏️", key=f"flag_{idx}"):
                        st.session_state[f"override_open_{idx}"] = True

                if st.session_state.get(f"override_open_{idx}"):
                    with st.form(key=f"override_form_{idx}"):
                        st.markdown("**Correct the verdict**")
                        arch_options = list(ARCHETYPES.keys())
                        default_arch = (
                            existing_override.correct_archetype_id
                            if existing_override
                            else (result.archetype.archetype_id if result.archetype else arch_options[0])
                        )
                        correct_arch = st.selectbox(
                            "Correct archetype",
                            options=arch_options,
                            index=arch_options.index(default_arch) if default_arch in arch_options else 0,
                            format_func=lambda k: f"{k} — {ARCHETYPES[k].label}",
                            key=f"form_arch_{idx}",
                        )
                        fc1, fc2, fc3 = st.columns(3)
                        with fc1:
                            opts1 = DIM_SCORE_OPTIONS["dim_1"]
                            default1 = existing_override.correct_dim_1 if existing_override else (result.dimensions["dim_1"].score if "dim_1" in result.dimensions else opts1[0])
                            correct_d1 = st.selectbox("Sector Purity", opts1, index=opts1.index(default1) if default1 in opts1 else 0, key=f"form_d1_{idx}")
                        with fc2:
                            opts2 = DIM_SCORE_OPTIONS["dim_2"]
                            default2 = existing_override.correct_dim_2 if existing_override else (result.dimensions["dim_2"].score if "dim_2" in result.dimensions else opts2[0])
                            correct_d2 = st.selectbox("Business Model", opts2, index=opts2.index(default2) if default2 in opts2 else 0, key=f"form_d2_{idx}")
                        with fc3:
                            opts3 = DIM_SCORE_OPTIONS["dim_3"]
                            default3 = existing_override.correct_dim_3 if existing_override else (result.dimensions["dim_3"].score if "dim_3" in result.dimensions else opts3[0])
                            correct_d3 = st.selectbox("Independence", opts3, index=opts3.index(default3) if default3 in opts3 else 0, key=f"form_d3_{idx}")
                        fit_opts = ["Match", "Partial Match", "No Match"]
                        default_fit = existing_override.correct_fit if existing_override else result.fit_verdict
                        correct_fit = st.selectbox("Target fit", fit_opts, index=fit_opts.index(default_fit) if default_fit in fit_opts else 0, key=f"form_fit_{idx}")
                        note = st.text_input("Note (optional — helps rule synthesis)", value=existing_override.note if existing_override else "", key=f"form_note_{idx}")

                        submitted = st.form_submit_button("Save correction")
                        if submitted:
                            from datetime import datetime, timezone
                            corr = Correction(
                                timestamp=datetime.now(timezone.utc).isoformat(),
                                company_name=company_label,
                                url=str(row[st.session_state.url_col]) if st.session_state.url_col else "",
                                summary_snippet=str(row[st.session_state.summary_col])[:200] if st.session_state.summary_col else "",
                                wrong_archetype_id=result.archetype.archetype_id if result.archetype else "",
                                wrong_archetype_label=result.archetype.archetype_label if result.archetype else "",
                                wrong_dim_1=result.dimensions["dim_1"].score if "dim_1" in result.dimensions else "",
                                wrong_dim_2=result.dimensions["dim_2"].score if "dim_2" in result.dimensions else "",
                                wrong_dim_3=result.dimensions["dim_3"].score if "dim_3" in result.dimensions else "",
                                wrong_fit=result.fit_verdict,
                                correct_archetype_id=correct_arch,
                                correct_archetype_label=ARCHETYPES[correct_arch].label,
                                correct_dim_1=correct_d1,
                                correct_dim_2=correct_d2,
                                correct_dim_3=correct_d3,
                                correct_fit=correct_fit,
                                note=note,
                            )
                            st.session_state.overrides[idx] = corr
                            # Replace any previous correction for this company, else append
                            st.session_state.corrections = [
                                c for c in st.session_state.corrections
                                if not (c.company_name == corr.company_name and c.url == corr.url)
                            ] + [corr]
                            st.session_state[f"override_open_{idx}"] = False
                            st.rerun()

                with st.expander(f"Debug — {company_label}"):
                    if result.model_used:
                        st.caption(f"Model: `{result.model_used}`")
                    if result.error:
                        st.error(result.error)
                    st.text_area("Raw model response", result.raw_response, height=250, key=f"raw_{idx}")

                st.divider()

        export_df = _build_export_df(df, st.session_state.results)
        st.download_button(
            "⬇  Download enriched CSV",
            data=export_df.to_csv(index=False),
            file_name="intruso_results.csv",
            mime="text/csv",
        )

    # ── Step 5: Chat ───────────────────────────────────────────────────────────

    st.header("5 · Chat with your data")
    st.caption(
        "Ask questions in plain English — answers are grounded in the loaded dataset."
    )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("data") is not None and not msg["data"].empty:
                st.dataframe(msg["data"], use_container_width=True)
            if msg.get("sql"):
                with st.expander("SQL used", expanded=False):
                    st.code(msg["sql"], language="sql")

    if question := st.chat_input("Ask a question about the data…"):
        st.session_state.chat_history.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                client = _get_client()
                resp = st.session_state.chat_db.ask(question, client)

            st.markdown(resp["answer"])
            if resp.get("data") is not None and not resp["data"].empty:
                st.dataframe(resp["data"], use_container_width=True)
            if resp.get("sql"):
                with st.expander("SQL used", expanded=False):
                    st.code(resp["sql"], language="sql")

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": resp["answer"],
                "data": resp.get("data"),
                "sql": resp.get("sql"),
            }
        )

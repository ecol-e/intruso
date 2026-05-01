import time

import anthropic
import pandas as pd
import streamlit as st

from analyser import AnalysisResult, analyse_row
from chat import DuckDBChat
from dimensions import DIMENSIONS, SCORING_LABELS, build_system_prompt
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
    "nace_col": None,
    "main_activity_col": None,
    "main_customers_col": None,
    "independence_col": None,
    "gruppo_col": None,
    "results": {},       # {row_index: AnalysisResult}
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


def _get_client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])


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
            for dim in DIMENSIONS:
                r[dim.label] = "—"
            r["Summary Verdict"] = "—"
            r["Match %"] = "—"
            r["Target Fit"] = "—"

        elif result.error == "Website unreachable":
            r["Status"] = "🔴 Unreachable"
            for dim in DIMENSIONS:
                r[dim.label] = "—"
            r["Summary Verdict"] = "⚠️ Inconclusive"
            r["Match %"] = "—"
            r["Target Fit"] = "✗ No Match"

        else:
            r["Status"] = "✅ Done"
            for dim in DIMENSIONS:
                dr = result.dimensions.get(dim.id)
                score = dr.score if dr else "Unknown"
                r[dim.label] = _badge(_SCORE_ICONS, score)  # type: ignore[arg-type]
            r["Summary Verdict"] = _badge(_VERDICT_ICONS, result.summary_verdict)
            r["Match %"] = f"{result.match_rate}%"
            r["Target Fit"] = _badge(_FIT_ICONS, result.fit_verdict)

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
            for dim in DIMENSIONS:
                r[f"{dim.label}_score"] = ""
                r[f"{dim.label}_evidence"] = ""
            r["summary_verdict"] = ""
            r["match_rate"] = ""
            r["mismatch_details"] = ""
            r["fit_verdict"] = ""
            r["fit_reasoning"] = ""
        else:
            for dim in DIMENSIONS:
                dr = result.dimensions.get(dim.id)
                r[f"{dim.label}_score"] = dr.score if dr else ""
                r[f"{dim.label}_evidence"] = dr.evidence if dr else ""
            r["summary_verdict"] = result.summary_verdict
            r["match_rate"] = result.match_rate
            r["mismatch_details"] = " | ".join(result.mismatch_details)
            r["fit_verdict"] = result.fit_verdict
            r["fit_reasoning"] = result.fit_reasoning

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
    st.subheader("Analysis Dimensions")
    for dim in DIMENSIONS:
        with st.expander(dim.label):
            st.caption(dim.description)
            scores = " · ".join(SCORING_LABELS[dim.scoring])
            st.caption(f"Scoring: {scores}")


# ── Main ───────────────────────────────────────────────────────────────────────

st.title("🔍 Intruso — Company Validation Tool")
st.caption(
    "Upload your CSV, run the AI analysis, then ask questions about your data in plain English."
)

# ── Step 1: Upload ─────────────────────────────────────────────────────────────

st.header("1 · Upload data")

uploaded = st.file_uploader(
    "Drag and drop your CSV file here",
    type=["csv"],
    label_visibility="collapsed",
)

if uploaded is not None:
    df_new = pd.read_csv(uploaded)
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

# ── Step 2: Map columns ────────────────────────────────────────────────────────

if st.session_state.df is not None:
    df = st.session_state.df
    cols = df.columns.tolist()

    st.header("2 · Map columns")

    c1, c2, c3 = st.columns(3)
    with c1:
        url_col = st.selectbox(
            "Website URL column ✱",
            options=cols,
            help="Column containing the company website URL",
        )
    with c2:
        summary_col = st.selectbox(
            "AI summary column ✱",
            options=cols,
            help="Column containing the AI-generated company summary to validate (e.g. Full overview)",
        )
    with c3:
        name_col_raw = st.selectbox(
            "Company name column",
            options=["(none)"] + cols,
            help="Optional — used to label rows in the results table",
        )

    with st.expander("Optional context columns (recommended for better D3 analysis)"):
        oc1, oc2, oc3 = st.columns(3)
        oc4, oc5 = st.columns(2)
        with oc1:
            nace_col_raw = st.selectbox("NACE / industry description", ["(none)"] + cols)
        with oc2:
            main_activity_col_raw = st.selectbox("Main activity", ["(none)"] + cols)
        with oc3:
            main_customers_col_raw = st.selectbox("Main customers", ["(none)"] + cols)
        with oc4:
            independence_col_raw = st.selectbox(
                "BvD Independence code",
                ["(none)"] + cols,
                help="Column with BvD independence code (D = independent, C = fully owned, etc.)",
            )
        with oc5:
            gruppo_col_raw = st.selectbox(
                "Group membership (Y/N)",
                ["(none)"] + cols,
                help="Column flagging whether the company is part of a group",
            )

    def _opt(v: str) -> str | None:
        return None if v == "(none)" else v

    st.session_state.url_col = url_col
    st.session_state.summary_col = summary_col
    st.session_state.name_col = _opt(name_col_raw)
    st.session_state.nace_col = _opt(nace_col_raw)
    st.session_state.main_activity_col = _opt(main_activity_col_raw)
    st.session_state.main_customers_col = _opt(main_customers_col_raw)
    st.session_state.independence_col = _opt(independence_col_raw)
    st.session_state.gruppo_col = _opt(gruppo_col_raw)

    # ── Step 3: Run ────────────────────────────────────────────────────────────

    st.header("3 · Run analysis")

    profile_ok = len(st.session_state.target_profile.strip()) >= 20
    if not profile_ok:
        st.warning("Fill in the **Target company profile** in the sidebar before running.")

    run_btn = st.button(
        "▶  Run all rows",
        type="primary",
        disabled=not profile_ok or st.session_state.running,
    )

    if run_btn:
        st.session_state.running = True
        st.session_state.results = {}
        n = len(df)

        progress_bar = st.progress(0, text="Starting…")
        status_text = st.empty()
        results_container = st.empty()

        try:
            client = _get_client()
            system_prompt = build_system_prompt(DIMENSIONS)

            for i, (idx, row) in enumerate(df.iterrows()):
                company_label = (
                    str(row[st.session_state.name_col])
                    if st.session_state.name_col
                    else f"Row {i + 1}"
                )
                status_text.caption(f"Analysing **{company_label}** ({i + 1} / {n})…")
                progress_bar.progress(i / n)

                url = str(row[url_col])
                page_text, method = fetch_page(url)

                def _col(col_key: str) -> str:
                    col = st.session_state.get(col_key)
                    return str(row[col]) if col and col in row.index else ""

                result = analyse_row(
                    page_text=page_text,
                    ai_summary=str(row[summary_col]),
                    target_profile=st.session_state.target_profile,
                    client=client,
                    dimensions=DIMENSIONS,
                    nace_description=_col("nace_col"),
                    main_activity=_col("main_activity_col"),
                    main_customers=_col("main_customers_col"),
                    independence_code=_col("independence_col"),
                    gruppo_yn=_col("gruppo_col"),
                    system_prompt=system_prompt,
                )
                result.scrape_method = method
                st.session_state.results[idx] = result

                with results_container.container():
                    st.dataframe(
                        _build_display_df(df, st.session_state.results),
                        use_container_width=True,
                        hide_index=True,
                    )

                time.sleep(1)  # polite crawl delay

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

        display_df = _build_display_df(df, st.session_state.results)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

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

import json

import duckdb
import pandas as pd
from google import genai
from google.genai import types

MODEL = "gemini-3.1-flash-lite-preview"

_SYSTEM_TEMPLATE = """You are a data analyst assistant. The user has loaded a company dataset into a table called `companies`.
Answer their questions by generating a single DuckDB SQL SELECT query.

Rules:
- Only generate SELECT statements. Refuse any INSERT, UPDATE, DELETE, DROP, or other mutations.
- The table name is always `companies`.
- Column names may contain spaces — quote them with double quotes if needed.
- Return ONLY a JSON object, no extra text:
  {{"sql": "<SELECT query>", "explanation": "<one plain-English sentence summarising the answer>"}}
- If the question cannot be answered with the available data, set "sql" to null and explain why in "explanation".

Table schema:
{schema}"""


class DuckDBChat:
    def __init__(self) -> None:
        self.conn = duckdb.connect()
        self._schema: str = ""

    # ── Loading ────────────────────────────────────────────────────────────────

    def load(self, df: pd.DataFrame) -> None:
        """Register the base CSV DataFrame as the `companies` table."""
        self.conn.execute("DROP TABLE IF EXISTS companies")
        self.conn.register("_df_import", df)
        self.conn.execute("CREATE TABLE companies AS SELECT * FROM _df_import")
        self._schema = self._describe()

    def merge_results(self, results_df: pd.DataFrame) -> None:
        """
        Merge analysis result columns into the companies table.
        results_df must have the same row order as the original CSV.
        """
        base = self.conn.execute("SELECT * FROM companies").df()
        for col in results_df.columns:
            base[col] = results_df[col].values
        self.conn.execute("DROP TABLE IF EXISTS companies")
        self.conn.register("_df_merged", base)
        self.conn.execute("CREATE TABLE companies AS SELECT * FROM _df_merged")
        self._schema = self._describe()

    # ── Schema ─────────────────────────────────────────────────────────────────

    def _describe(self) -> str:
        rows = self.conn.execute("DESCRIBE companies").df()
        return "\n".join(
            f"- {r['column_name']} ({r['column_type']})"
            for _, r in rows.iterrows()
        )

    @property
    def schema(self) -> str:
        return self._schema

    # ── Querying ───────────────────────────────────────────────────────────────

    def ask(self, question: str, client: genai.Client) -> dict:
        """
        Translate a natural-language question into SQL, execute it, and return:
        {"answer": str, "sql": str | None, "data": DataFrame | None, "error": str | None}
        """
        system = _SYSTEM_TEMPLATE.format(schema=self._schema)

        response = client.models.generate_content(
            model=MODEL,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=512,
            ),
        )

        raw = response.text.strip()
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {
                "answer": "I had trouble understanding the question. Could you rephrase it?",
                "sql": None,
                "data": None,
                "error": "JSON parse error on LLM response",
            }

        sql: str | None = parsed.get("sql")
        explanation: str = parsed.get("explanation", "")

        if not sql:
            return {"answer": explanation, "sql": None, "data": None, "error": None}

        # Guard: only SELECT allowed
        if not sql.strip().upper().startswith("SELECT"):
            return {
                "answer": "Only read-only queries are allowed.",
                "sql": sql,
                "data": None,
                "error": "Non-SELECT query blocked",
            }

        try:
            result_df = self.conn.execute(sql).df()
        except Exception as exc:
            return {
                "answer": f"The query failed — try rephrasing your question. ({exc})",
                "sql": sql,
                "data": None,
                "error": str(exc),
            }

        # Format scalar answers inline
        if len(result_df) == 1 and len(result_df.columns) == 1:
            value = result_df.iloc[0, 0]
            answer = f"{explanation} **{value}**"
            return {"answer": answer, "sql": sql, "data": None, "error": None}

        return {"answer": explanation, "sql": sql, "data": result_df, "error": None}

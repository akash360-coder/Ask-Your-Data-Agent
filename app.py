"""Streamlit interface for natural-language database questions."""

from __future__ import annotations

import io
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from agent.charts import make_chart
from agent.llm import MODEL_BUSY_MESSAGE
from agent.pipeline import Answer, ask
from agent.schema import describe_schema
from agent.uploads import MAX_FILES, build_db_from_csvs


ROOT = Path(__file__).resolve().parent
DEMO_DB = ROOT / "data" / "demo.sqlite"
DEMO_NOTES = ROOT / "data" / "demo_notes.md"
QUESTION_LIMIT = 20


@st.cache_data(show_spinner=False)
def _cached_schema(db_path: str) -> str:
    """Cache schema descriptions by database path."""
    return describe_schema(db_path)


def _uploaded_database(
    uploaded_files: list[st.runtime.uploaded_file_manager.UploadedFile],
) -> str | None:
    """Return a cached temporary database for the current CSV upload set."""
    if not uploaded_files:
        return None
    if len(uploaded_files) > MAX_FILES:
        st.error(f"Upload no more than {MAX_FILES} CSV files.")
        return None
    names = [uploaded_file.name for uploaded_file in uploaded_files]
    if len(names) != len(set(names)):
        st.error("Each uploaded CSV must have a unique filename.")
        return None

    cache_key = tuple(
        (uploaded_file.name, uploaded_file.size) for uploaded_file in uploaded_files
    )
    upload_cache: dict[tuple[tuple[str, int], ...], str] = st.session_state.setdefault(
        "upload_db_cache", {}
    )
    if cache_key in upload_cache:
        return upload_cache[cache_key]

    try:
        files = {
            uploaded_file.name: io.BytesIO(uploaded_file.getvalue())
            for uploaded_file in uploaded_files
        }
        db_path = build_db_from_csvs(files)
    except (
        OSError,
        UnicodeDecodeError,
        ValueError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        sqlite3.Error,
    ) as error:
        st.error(f"Could not read the uploaded CSV files: {error}")
        return None

    upload_cache[cache_key] = db_path
    return db_path


def _render_answer(answer: Answer, history_index: int) -> None:
    """Render one answer and persist feedback after a thumbs response."""
    with st.chat_message("assistant"):
        if answer.status == "refused":
            st.warning(answer.message)
        elif answer.status == "error":
            if answer.model_error and MODEL_BUSY_MESSAGE in answer.message:
                st.error(MODEL_BUSY_MESSAGE)
            else:
                st.error(answer.message)
        else:
            with st.expander("Generated SQL", expanded=False):
                st.code(answer.sql, language="sql")
            st.write(answer.explanation)
            if answer.df is not None:
                st.dataframe(answer.df, use_container_width=True)
            if answer.truncated:
                st.caption("Showing the first 1,000 rows.")
            if answer.df is not None:
                figure = make_chart(answer.df, answer.chart_type)
                if figure is not None:
                    st.plotly_chart(figure, use_container_width=True)

        if answer.status != "ok":
            with st.expander("Generated SQL", expanded=True):
                st.code(answer.sql or "No SQL generated.", language="sql")

        if answer.status == "ok":
            feedback_key = f"feedback-{history_index}"
            feedback = st.feedback("thumbs", key=feedback_key)
            logged_feedback: set[int] = st.session_state.setdefault(
                "logged_feedback", set()
            )
            if feedback is not None and history_index not in logged_feedback:
                verdict = "up" if feedback == 1 else "down"
                item = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "question": answer.question,
                    "sql": answer.sql,
                    "verdict": verdict,
                }
                try:
                    with (ROOT / "feedback.jsonl").open("a", encoding="utf-8") as file:
                        file.write(json.dumps(item, ensure_ascii=False) + "\n")
                except OSError as error:
                    st.warning(f"Could not save feedback: {error}")
                else:
                    logged_feedback.add(history_index)


def main() -> None:
    """Run the Streamlit chat application."""
    st.set_page_config(page_title="Ask-Your-Data Agent", layout="wide")
    st.title("Ask-Your-Data Agent")
    st.caption("Ask questions about your data in plain English.")

    api_key_override: str | None = None
    with st.sidebar:
        mode = st.radio(
            "Data source",
            ("Demo: synthetic e-commerce", "Upload my CSVs"),
        )
        provider = os.environ.get("LLM_PROVIDER", "gemini").strip().casefold()
        key_names = {
            "gemini": "GEMINI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }
        key_name = key_names.get(provider)
        if key_name is None:
            st.warning("Set LLM_PROVIDER to either 'gemini' or 'anthropic'.")
        else:
            api_key = os.environ.get(key_name)
            if provider == "gemini":
                api_key_override = st.text_input(
                    "Use your own Gemini API key (optional)",
                    type="password",
                )
            if not api_key and st.runtime.exists():
                try:
                    api_key = st.secrets.get(key_name)
                except StreamlitSecretNotFoundError:
                    api_key = None
            if not api_key and not api_key_override:
                st.warning(f"No model API key configured. Set `{key_name}` to continue.")

    db_path: str | None = None
    notes = ""
    selected_question: str | None = None
    if mode == "Demo: synthetic e-commerce":
        st.info("Synthetic data, for demonstration only")
        if DEMO_DB.is_file():
            db_path = str(DEMO_DB)
            notes = DEMO_NOTES.read_text(encoding="utf-8")
        else:
            st.error("The demo database is missing. Build it with scripts/build_demo_db.py.")
        dataset_key: tuple[object, ...] = ("demo",)
        examples = (
            "Which product categories generated the most delivered revenue?",
            "How many purchases were delivered in each month of 2023?",
            "How many customers are in each customer group?",
            "What was the average review rating for each payment method?",
            "What share of delivered revenue came from Champions?",
        )
    else:
        st.warning(
            "Free-tier AI model: do not upload sensitive or private data."
        )
        uploaded_files = st.file_uploader(
            "Upload CSV files",
            type=["csv"],
            accept_multiple_files=True,
        )
        db_path = _uploaded_database(uploaded_files or [])
        upload_key = (
            tuple(
                (uploaded_file.name, uploaded_file.size)
                for uploaded_file in uploaded_files
            )
            if uploaded_files
            else None
        )
        dataset_key = ("upload", upload_key)
        examples = (
            "How many rows are in each table?",
            "Which table contains the most rows?",
        )

    if st.session_state.get("active_dataset") != dataset_key:
        st.session_state["chat_history"] = []
        st.session_state["active_dataset"] = dataset_key
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("question_count", 0)

    if db_path is not None:
        schema = _cached_schema(db_path)
        with st.expander("Tables and columns"):
            st.code(schema)

        with st.sidebar:
            st.subheader("Try asking")
            for index, example in enumerate(examples):
                if st.button(example, key=f"example-{index}"):
                    selected_question = example

    for history_index, entry in enumerate(st.session_state["chat_history"]):
        with st.chat_message("user"):
            st.write(entry["question"])
        _render_answer(entry["answer"], history_index)

    questions_remaining = QUESTION_LIMIT - st.session_state["question_count"]
    if questions_remaining <= 0:
        st.info("You have reached the 20-question limit for this session.")
    question_from_chat = st.chat_input(
        "Ask a question about your data",
        disabled=db_path is None or questions_remaining <= 0,
    )
    question = selected_question or question_from_chat
    if not question:
        return
    if db_path is None:
        st.warning("Choose a data source before asking a question.")
        return
    if questions_remaining <= 0:
        st.info("You have reached the 20-question limit for this session.")
        return

    st.session_state["question_count"] += 1
    with st.chat_message("user"):
        st.write(question)
    with st.spinner("Analyzing your question..."):
        answer = ask(
            question,
            db_path,
            schema=_cached_schema(db_path),
            notes=notes,
            api_key=api_key_override or None,
        )
    st.session_state["chat_history"].append({"question": question, "answer": answer})
    _render_answer(answer, len(st.session_state["chat_history"]) - 1)


if __name__ == "__main__":
    main()

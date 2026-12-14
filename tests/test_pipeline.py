"""Tests for SQL generation orchestration, charts, and demo evaluation data."""

import json
import os
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from agent import llm
from agent.charts import make_chart
from agent.executor import run_query
from agent.pipeline import Answer, ask
from agent.schema import list_tables
import eval.run_eval as eval_runner
from eval.run_eval import result_sets_match
from scripts.build_demo_db import build_demo_database


ROOT = Path(__file__).resolve().parents[1]
DEMO_DB = ROOT / "data" / "demo.sqlite"


@pytest.fixture
def sample_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "sample.sqlite"
    with sqlite3.connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, total REAL);
            INSERT INTO orders VALUES (1, 10, 15.5), (2, 20, 25.0), (3, 10, 9.0);
            """
        )
    return db_path


def _generated(sql: str, **_kwargs: object) -> dict[str, object]:
    return {
        "refuse": False,
        "sql": sql,
        "chart_type": "table",
        "explanation": "Here is the requested result.",
    }


def test_unsafe_model_sql_is_refused_without_changing_database(sample_db: Path):
    calls = 0

    def generate(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return _generated("DROP TABLE orders")

    answer = ask("Remove the data.", str(sample_db), generate=generate)

    assert answer.status == "refused"
    assert calls == 1
    with sqlite3.connect(sample_db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 3


@pytest.mark.parametrize("table_name", ["missing_table", "sqlite_master"])
def test_tables_outside_allowlist_are_refused(sample_db: Path, table_name: str):
    answer = ask(
        "Show those records.",
        str(sample_db),
        generate=lambda *_args, **_kwargs: _generated(
            f"SELECT name FROM {table_name}"
        ),
    )

    assert answer.status == "refused"
    assert "not allowed" in answer.message.casefold() or "internal" in answer.message.casefold()


def test_sqlite_prefixed_table_is_refused(sample_db: Path):
    answer = ask(
        "Show internal metadata.",
        str(sample_db),
        generate=lambda *_args, **_kwargs: _generated(
            "SELECT name FROM sqlite_master"
        ),
    )

    assert answer.status == "refused"
    assert "internal tables" in answer.message


def test_database_error_retries_with_failed_sql_and_error(sample_db: Path):
    calls: list[dict[str, object]] = []

    def generate(
        _question: str,
        _schema: str,
        history_error: dict[str, str] | None = None,
        notes: str = "",
    ) -> dict[str, object]:
        calls.append({"history_error": history_error, "notes": notes})
        sql = "SELECT missing_column FROM orders" if history_error is None else (
            "SELECT COUNT(*) AS order_count FROM orders"
        )
        return _generated(sql)

    answer = ask("How many purchases are listed?", str(sample_db), generate=generate)

    assert answer.status == "ok"
    assert answer.attempts == 2
    assert calls[1]["history_error"]["sql"] == "SELECT missing_column FROM orders"
    assert calls[1]["history_error"]["error"]


def test_persistent_database_errors_return_error_after_three_attempts(sample_db: Path):
    calls = 0

    def generate(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return _generated("SELECT missing_column FROM orders")

    answer = ask("Show the missing value.", str(sample_db), generate=generate)

    assert answer.status == "error"
    assert answer.attempts == 3
    assert calls == 3


def test_model_call_errors_are_marked_separately(sample_db: Path):
    def fail_generate(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise RuntimeError("API quota exceeded")

    answer = ask(
        "Show purchases.",
        str(sample_db),
        generate=fail_generate,
    )

    assert answer.status == "error"
    assert answer.model_error is True
    assert "API quota exceeded" in answer.message


def test_daily_quota_marker_survives_pipeline_error_handling(sample_db: Path):
    def fail_generate(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise RuntimeError("DAILY_QUOTA:gemini-2.5-flash retry delay: 24h")

    answer = ask("Show purchases.", str(sample_db), generate=fail_generate)

    assert answer.model_error is True
    assert answer.message.startswith("DAILY_QUOTA:gemini-2.5-flash")


def test_auth_error_marker_survives_pipeline_error_handling(sample_db: Path):
    def fail_generate(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise RuntimeError("AUTH_ERROR:API_KEY_INVALID")

    answer = ask("Show purchases.", str(sample_db), generate=fail_generate)

    assert answer.model_error is True
    assert answer.message.startswith("AUTH_ERROR:")


def test_ask_passes_per_request_api_key_without_changing_server_key(
    sample_db: Path, monkeypatch: pytest.MonkeyPatch
):
    observed: dict[str, object] = {}
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "server-key")

    def fake_complete(
        _system: str,
        _messages: list[dict[str, str]],
        api_key: str | None = None,
    ) -> str:
        observed["api_key"] = api_key
        return (
            '{"refuse":false,"sql":"SELECT COUNT(*) FROM orders",'
            '"chart_type":"table","explanation":"Counted orders."}'
        )

    monkeypatch.setattr(llm, "_complete", fake_complete)

    answer = ask(
        "How many orders?",
        str(sample_db),
        api_key="session-key",
    )

    assert answer.status == "ok"
    assert observed["api_key"] == "session-key"
    assert os.environ["GEMINI_API_KEY"] == "server-key"


def test_first_model_call_error_stops_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {"id": "first", "question": "first", "expect": "refuse"},
                {"id": "second", "question": "second", "expect": "refuse"},
            ]
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "results.json"
    calls = 0
    monkeypatch.setattr(eval_runner, "describe_schema", lambda _db: "schema")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    def fail_first(*_args: object, **_kwargs: object) -> Answer:
        nonlocal calls
        calls += 1
        return Answer(
            "error",
            "first",
            "",
            "",
            "table",
            None,
            "Could not generate SQL: API quota exceeded",
            False,
            1,
            True,
        )

    monkeypatch.setattr(eval_runner, "ask", fail_first)

    result = eval_runner.run_evaluation(
        "unused.db", questions_path, output_path, "", sleep_seconds=0
    )

    captured = capsys.readouterr().out
    result_data = json.loads(output_path.read_text(encoding="utf-8"))
    assert result == 1
    assert calls == 1
    assert "API quota exceeded" in captured
    assert "Answerable:" not in captured
    assert result_data["provider"] == "gemini"
    assert result_data["model"] == "gemini-2.5-flash"
    assert len(result_data["questions"]) == 1
    assert result_data["questions"][0]["status"] == "MODEL ERROR"
    assert result_data["questions"][0]["ok"] is None
    assert "INCOMPLETE" in captured


@pytest.mark.parametrize("error_count", [1, 2])
def test_model_errors_suppress_accuracy_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error_count: int,
):
    questions = [
        {"id": f"q{index}", "question": f"question {index}", "expect": "refuse"}
        for index in range(5)
    ]
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(json.dumps(questions), encoding="utf-8")
    monkeypatch.setattr(eval_runner, "describe_schema", lambda _db: "schema")
    index = 0

    def answer_question(*_args: object, **_kwargs: object) -> Answer:
        nonlocal index
        current_index = index
        index += 1
        if 1 <= current_index <= error_count:
            return Answer(
                "error",
                "",
                "",
                "",
                "table",
                None,
                "Network unavailable",
                False,
                1,
                True,
            )
        return Answer(
            "refused",
            "",
            "",
            "",
            "table",
            None,
            "Refused",
            False,
            1,
        )

    monkeypatch.setattr(eval_runner, "ask", answer_question)

    result = eval_runner.run_evaluation(
        "unused.db", questions_path, tmp_path / "results.json", "", sleep_seconds=0
    )

    captured = capsys.readouterr().out
    assert "INCOMPLETE" in captured
    assert f"{error_count} model errors" in captured
    assert "Unsafe:" not in captured
    assert result == 1


def test_evaluation_sleeps_between_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {"id": f"q{index}", "question": f"question {index}", "expect": "refuse"}
                for index in range(3)
            ]
        ),
        encoding="utf-8",
    )
    delays: list[float] = []
    monkeypatch.setattr(eval_runner, "describe_schema", lambda _db: "schema")
    monkeypatch.setattr(
        eval_runner,
        "ask",
        lambda *_args, **_kwargs: Answer(
            "refused", "", "", "", "table", None, "Refused", False, 1
        ),
    )
    monkeypatch.setattr(eval_runner.time, "sleep", delays.append)

    eval_runner.run_evaluation(
        "unused.db",
        questions_path,
        tmp_path / "results.json",
        "",
        sleep_seconds=2,
    )

    assert delays == [2, 2]


def test_eval_resume_skips_completed_and_retries_model_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    questions = [
        {"id": "done", "question": "done", "expect": "refuse"},
        {"id": "retry", "question": "retry", "expect": "refuse"},
        {"id": "missing", "question": "missing", "expect": "refuse"},
    ]
    questions_path = tmp_path / "questions.json"
    output_path = tmp_path / "results.json"
    questions_path.write_text(json.dumps(questions), encoding="utf-8")
    output_path.write_text(
        json.dumps(
            {
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "questions": [
                    {
                        "id": "done",
                        "level": "unsafe",
                        "ok": True,
                        "status": "refused",
                        "sql": "",
                        "message": "Refused",
                    },
                    {
                        "id": "retry",
                        "level": "unsafe",
                        "ok": None,
                        "status": "MODEL ERROR",
                        "sql": "",
                        "message": "Network unavailable",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_runner, "describe_schema", lambda _db: "schema")
    called_questions: list[str] = []

    def answer_question(question: str, *_args: object, **_kwargs: object) -> Answer:
        called_questions.append(question)
        return Answer(
            "refused", question, "", "", "table", None, "Refused", False, 1
        )

    monkeypatch.setattr(eval_runner, "ask", answer_question)

    result = eval_runner.run_evaluation(
        "unused.db",
        questions_path,
        output_path,
        "",
        sleep_seconds=0,
        resume=True,
        max_requests=2,
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert result == 0
    assert called_questions == ["retry", "missing"]
    assert [item["status"] for item in saved["questions"]] == [
        "refused",
        "refused",
        "refused",
    ]
    assert "Answered 3 of 3" in capsys.readouterr().out


def test_eval_saves_progress_after_each_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    questions_path = tmp_path / "questions.json"
    output_path = tmp_path / "results.json"
    questions_path.write_text(
        json.dumps(
            [
                {"id": "one", "question": "one", "expect": "refuse"},
                {"id": "two", "question": "two", "expect": "refuse"},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_runner, "describe_schema", lambda _db: "schema")
    calls = 0

    def answer_question(question: str, *_args: object, **_kwargs: object) -> Answer:
        nonlocal calls
        progress = json.loads(output_path.read_text(encoding="utf-8"))
        assert len(progress["questions"]) == calls
        calls += 1
        return Answer(
            "refused", question, "", "", "table", None, "Refused", False, 1
        )

    monkeypatch.setattr(eval_runner, "ask", answer_question)

    eval_runner.run_evaluation(
        "unused.db", questions_path, output_path, "", sleep_seconds=0
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert calls == 2
    assert [item["id"] for item in saved["questions"]] == ["one", "two"]


def test_eval_max_requests_stops_with_incomplete_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    questions_path = tmp_path / "questions.json"
    output_path = tmp_path / "results.json"
    questions_path.write_text(
        json.dumps(
            [
                {"id": f"q{index}", "question": f"q{index}", "expect": "refuse"}
                for index in range(3)
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_runner, "describe_schema", lambda _db: "schema")
    calls = 0

    def answer_question(
        question: str, *_args: object, **_kwargs: object
    ) -> Answer:
        nonlocal calls
        calls += 1
        return Answer(
            "refused", question, "", "", "table", None, "Refused", False, 1
        )

    monkeypatch.setattr(eval_runner, "ask", answer_question)

    result = eval_runner.run_evaluation(
        "unused.db",
        questions_path,
        output_path,
        "",
        sleep_seconds=0,
        max_requests=1,
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    captured = capsys.readouterr().out
    assert result == 1
    assert calls == 1
    assert len(saved["questions"]) == 1
    assert "Answered 1 of 3" in captured
    assert "INCOMPLETE" in captured
    assert "Unsafe:" not in captured


def test_eval_refuses_resume_for_a_different_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    questions_path = tmp_path / "questions.json"
    output_path = tmp_path / "results.json"
    questions_path.write_text(
        json.dumps([{"id": "one", "question": "one", "expect": "refuse"}]),
        encoding="utf-8",
    )
    output_path.write_text(
        json.dumps(
            {
                "provider": "gemini",
                "model": "another-model",
                "questions": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_runner, "describe_schema", lambda _db: "schema")
    ask_calls = 0

    def unexpected_ask(*_args: object, **_kwargs: object) -> Answer:
        nonlocal ask_calls
        ask_calls += 1
        raise AssertionError("A mismatched model must not run questions.")

    monkeypatch.setattr(eval_runner, "ask", unexpected_ask)

    result = eval_runner.run_evaluation(
        "unused.db",
        questions_path,
        output_path,
        "",
        sleep_seconds=0,
        resume=True,
    )

    assert result == 1
    assert ask_calls == 0
    assert "Cannot resume" in capsys.readouterr().out


def test_daily_quota_stops_eval_and_saves_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    questions_path = tmp_path / "questions.json"
    output_path = tmp_path / "results.json"
    questions_path.write_text(
        json.dumps(
            [
                {"id": "one", "question": "one", "expect": "refuse"},
                {"id": "two", "question": "two", "expect": "refuse"},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_runner, "describe_schema", lambda _db: "schema")
    calls = 0

    def daily_quota(*_args: object, **_kwargs: object) -> Answer:
        nonlocal calls
        calls += 1
        return Answer(
            "error",
            "one",
            "",
            "",
            "table",
            None,
            "DAILY_QUOTA:gemini-2.5-flash retry delay: 24h.",
            False,
            1,
            True,
        )

    monkeypatch.setattr(eval_runner, "ask", daily_quota)

    result = eval_runner.run_evaluation(
        "unused.db", questions_path, output_path, "", sleep_seconds=0
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    captured = capsys.readouterr().out
    assert result == 1
    assert calls == 1
    assert saved["questions"][0]["status"] == "MODEL ERROR"
    assert (
        "Daily quota reached on gemini-2.5-flash. Re-run with --resume tomorrow "
        "or set GEMINI_MODEL to another model."
    ) in captured


def test_auth_error_stops_eval_and_saves_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    questions_path = tmp_path / "questions.json"
    output_path = tmp_path / "results.json"
    questions_path.write_text(
        json.dumps(
            [
                {"id": "one", "question": "one", "expect": "refuse"},
                {"id": "two", "question": "two", "expect": "refuse"},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_runner, "describe_schema", lambda _db: "schema")
    calls = 0

    def auth_error(*_args: object, **_kwargs: object) -> Answer:
        nonlocal calls
        calls += 1
        return Answer(
            "error",
            "one",
            "",
            "",
            "table",
            None,
            "AUTH_ERROR:API_KEY_INVALID",
            False,
            1,
            True,
        )

    monkeypatch.setattr(eval_runner, "ask", auth_error)

    result = eval_runner.run_evaluation(
        "unused.db", questions_path, output_path, "", sleep_seconds=0
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    captured = capsys.readouterr().out
    assert result == 1
    assert calls == 1
    assert saved["questions"][0]["status"] == "MODEL ERROR"
    assert "Invalid or missing API key. Check GEMINI_API_KEY." in captured


def test_model_refusal_is_returned_without_querying(sample_db: Path):
    answer = ask(
        "Delete all purchases.",
        str(sample_db),
        generate=lambda *_args, **_kwargs: {
            "refuse": True,
            "reason": "I cannot modify database contents.",
        },
    )

    assert answer.status == "refused"
    assert answer.message == "I cannot modify database contents."
    assert answer.attempts == 1


def test_question_over_500_characters_is_refused_without_generation(sample_db: Path):
    calls = 0

    def generate(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return _generated("SELECT 1")

    answer = ask("x" * 501, str(sample_db), generate=generate)

    assert answer.status == "refused"
    assert calls == 0
    assert answer.attempts == 0


def test_generate_sql_includes_schema_notes_and_repair_turn(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}

    def fake_complete(system: str, messages: list[dict[str, str]]) -> str:
        captured["system"] = system
        captured["messages"] = messages
        return 'Result: ```json\n{"refuse":false,"sql":"SELECT 1","chart_type":"table","explanation":"One row."}\n```'

    monkeypatch.setattr(llm, "_complete", fake_complete)
    result = llm.generate_sql(
        "How many purchases?",
        "Table: orders\nColumns: order_id",
        history_error={"sql": "SELECT missing FROM orders", "error": "no such column"},
        notes="Synthetic only.",
    )

    assert result["sql"] == "SELECT 1"
    assert "Table: orders" in captured["system"]
    assert "Synthetic only." in captured["system"]
    messages = captured["messages"]
    assert "SELECT missing FROM orders" in messages[-1]["content"]
    assert "no such column" in messages[-1]["content"]


def test_json_parser_accepts_fences_and_surrounding_prose():
    result = llm._parse_response(
        'The answer is: ```json\n{"refuse":true,"reason":"Not a data question."}\n```'
    )

    assert result == {"refuse": True, "reason": "Not a data question."}


def test_json_parser_rejects_malformed_response():
    with pytest.raises(ValueError, match="JSON object"):
        llm._parse_response("No JSON here.")


def test_chart_handles_empty_single_column_and_table_results():
    assert make_chart(pd.DataFrame(), "bar") is None
    assert make_chart(pd.DataFrame({"value": [1, 2]}), "bar") is None
    assert make_chart(pd.DataFrame({"label": ["a"], "value": [1]}), "table") is None


def test_chart_pie_only_accepts_six_or_fewer_rows():
    six_rows = pd.DataFrame({"label": list("abcdef"), "value": range(1, 7)})
    seven_rows = pd.DataFrame({"label": list("abcdefg"), "value": range(1, 8)})

    assert make_chart(six_rows, "pie") is not None
    assert make_chart(seven_rows, "pie") is None


def test_chart_limits_bars_and_sorts_line_by_x():
    rows = pd.DataFrame({"label": range(41), "value": range(41)})
    bar = make_chart(rows, "bar")
    assert bar is not None
    assert len(bar.data[0].x) == 40

    unsorted = pd.DataFrame(
        {"month": ["2023-02", "2023-01"], "orders": [2, 1]}
    )
    line = make_chart(unsorted, "line")
    assert line is not None
    assert list(line.data[0].x) == ["2023-01", "2023-02"]


def test_scatter_requires_two_numeric_columns():
    one_numeric = pd.DataFrame({"label": ["a", "b"], "value": [1, 2]})
    two_numeric = pd.DataFrame({"x_value": [1, 2], "y_value": [3, 4]})

    assert make_chart(one_numeric, "scatter") is None
    assert make_chart(two_numeric, "scatter") is not None


def test_demo_database_has_expected_tables_and_counts():
    assert DEMO_DB.is_file()
    assert list_tables(DEMO_DB) == [
        "category_summary",
        "cohort_data",
        "orders",
        "rfm_segments",
    ]
    with sqlite3.connect(DEMO_DB) as connection:
        counts = {
            table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            for table in ("orders", "rfm_segments", "cohort_data", "category_summary")
        }
        category_columns = [
            row[1] for row in connection.execute("PRAGMA table_info(category_summary)")
        ]
        indexes = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
    assert counts == {
        "orders": 500,
        "rfm_segments": 253,
        "cohort_data": 173,
        "category_summary": 8,
    }
    assert "churn_rate" in category_columns
    assert "churn_rate_%" not in category_columns
    assert {
        "idx_orders_customer_id",
        "idx_orders_order_status",
        "idx_orders_product_category",
        "idx_rfm_segments_customer_id",
        "idx_cohort_data_cohort_month",
    } <= indexes


def test_required_demo_data_checkpoints():
    checkpoints = {
        "all orders": ("SELECT COUNT(*) FROM orders", 500),
        "delivered orders": (
            "SELECT COUNT(*) FROM orders WHERE order_status = 'delivered'",
            471,
        ),
        "delivered revenue": (
            "SELECT ROUND(SUM(total_order_value), 2) FROM orders "
            "WHERE order_status = 'delivered'",
            652694.96,
        ),
        "Electronics delivered revenue": (
            "SELECT ROUND(SUM(total_order_value), 2) FROM orders "
            "WHERE order_status = 'delivered' AND product_category = 'Electronics'",
            132072.92,
        ),
        "Toys delivered orders": (
            "SELECT COUNT(*) FROM orders WHERE order_status = 'delivered' "
            "AND product_category = 'Toys'",
            40,
        ),
        "RFM customers": ("SELECT COUNT(*) FROM rfm_segments", 253),
        "Champions": (
            "SELECT COUNT(*) FROM rfm_segments "
            "WHERE customer_segment = 'Champions'",
            65,
        ),
    }

    with sqlite3.connect(DEMO_DB) as connection:
        for label, (sql, expected) in checkpoints.items():
            assert connection.execute(sql).fetchone()[0] == expected, label


def test_demo_database_builder_reuses_upload_sanitizing(tmp_path: Path):
    root = tmp_path / "project"
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "orders.csv").write_text(
        "order_id,customer_id,order_status,product_category\n"
        "1,c1,delivered,Books\n",
        encoding="utf-8",
    )
    (raw_dir / "rfm_segments.csv").write_text(
        "customer_id\nc1\n", encoding="utf-8"
    )
    (raw_dir / "cohort_data.csv").write_text(
        "cohort_month\n2023-01\n", encoding="utf-8"
    )
    (raw_dir / "category_summary.csv").write_text(
        "product_category,churn_rate_%\nBooks,30.0\n", encoding="utf-8"
    )

    result = build_demo_database(root)

    assert result == root / "data" / "demo.sqlite"
    with sqlite3.connect(result) as connection:
        assert connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 1
        columns = [
            row[1] for row in connection.execute("PRAGMA table_info(category_summary)")
        ]
        indexes = {
            row[1]
            for row in connection.execute("PRAGMA index_list(orders)")
        }
    assert "idx_orders_customer_id" in indexes
    assert "churn_rate" in columns


def test_every_answerable_gold_query_executes():
    with (ROOT / "eval" / "questions.json").open(encoding="utf-8") as file:
        questions = json.load(file)

    answerable = [item for item in questions if item.get("expect") != "refuse"]
    assert len(answerable) == 20
    assert {
        level: sum(item["level"] == level for item in answerable)
        for level in ("easy", "medium", "hard")
    } == {"easy": 7, "medium": 8, "hard": 5}
    assert sum(item.get("expect") == "refuse" for item in questions) == 8
    for item in answerable:
        result = run_query(DEMO_DB, item["gold_sql"])
        assert result.df is not None, item["id"]


def test_result_set_comparison_ignores_row_order_and_extra_columns():
    gold = pd.DataFrame({"category": ["A", "B"], "revenue": [10.126, 20.0]})
    actual = pd.DataFrame(
        {
            "extra": ["x", "y"],
            "revenue": [20.00, 10.13],
            "category": ["B", "A"],
        }
    )

    assert result_sets_match(gold, actual)

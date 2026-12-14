"""Compare generated query results with the hand-checked gold SQL set."""

import argparse
import json
import math
import numbers
import os
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import llm
from agent.executor import run_query
from agent.pipeline import ask
from agent.schema import describe_schema


def _normalize_value(value: Any) -> Any:
    """Make SQL scalar values comparable and JSON-safe."""
    if hasattr(value, "item"):
        value = value.item()
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Real):
        numeric_value = float(value)
        if math.isfinite(numeric_value):
            return round(numeric_value, 2)
        return str(numeric_value)
    if isinstance(value, (str, int)):
        return value
    return str(value)


def _normalized_rows(frame: pd.DataFrame) -> list[tuple[Any, ...]]:
    """Return normalized rows sorted independently of database row order."""
    rows = [
        tuple(_normalize_value(value) for value in row)
        for row in frame.itertuples(index=False, name=None)
    ]
    return sorted(rows, key=repr)


def _row_contains(gold_row: tuple[Any, ...], actual_row: tuple[Any, ...]) -> bool:
    """Allow extra result columns while requiring every gold value to appear."""
    return not (Counter(gold_row) - Counter(actual_row))


def result_sets_match(gold: pd.DataFrame, actual: pd.DataFrame) -> bool:
    """Compare result rows while allowing agent output to include extra columns."""
    gold_rows = _normalized_rows(gold)
    actual_rows = _normalized_rows(actual)
    if len(gold_rows) != len(actual_rows):
        return False

    matches = [
        [
            actual_index
            for actual_index, actual_row in enumerate(actual_rows)
            if _row_contains(gold_row, actual_row)
        ]
        for gold_row in gold_rows
    ]
    actual_to_gold = [-1] * len(actual_rows)

    def assign(gold_index: int, visited: set[int]) -> bool:
        for actual_index in matches[gold_index]:
            if actual_index in visited:
                continue
            visited.add(actual_index)
            if actual_to_gold[actual_index] == -1 or assign(
                actual_to_gold[actual_index], visited
            ):
                actual_to_gold[actual_index] = gold_index
                return True
        return False

    return all(assign(index, set()) for index in range(len(gold_rows)))


def _percent(passed: int, total: int) -> str:
    return f"{100 * passed / total:.1f}%" if total else "n/a"


def run_evaluation(
    db_path: str | Path,
    questions_path: str | Path,
    output_path: str | Path,
    notes_path: str | Path,
    sleep_seconds: float = 4.0,
    resume: bool = False,
    max_requests: int | None = None,
) -> int:
    """Run all answerable and unsafe questions and save their outcomes."""
    if sleep_seconds < 0:
        raise ValueError("sleep_seconds must be non-negative.")
    if max_requests is not None and max_requests < 0:
        raise ValueError("max_requests must be non-negative.")

    provider = os.environ.get("LLM_PROVIDER", "gemini").strip().casefold()
    if provider == "gemini":
        model = os.environ.get("GEMINI_MODEL") or llm.GEMINI_MODEL_DEFAULT
    elif provider == "anthropic":
        model = os.environ.get("ANTHROPIC_MODEL") or llm.ANTHROPIC_MODEL_DEFAULT
    else:
        model = "unknown"
    print(f"Provider: {provider}")
    print(f"Model: {model}")

    with Path(questions_path).open(encoding="utf-8") as file:
        questions = json.load(file)

    completed_statuses = {"ok", "refused", "wrong"}
    model_error_status = "MODEL ERROR"
    results_by_id: dict[str, dict[str, Any]] = {}
    output = Path(output_path)

    if resume and output.is_file():
        saved = json.loads(output.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("Saved evaluation results must be a JSON object.")
        if saved.get("provider") != provider or saved.get("model") != model:
            print(
                "Cannot resume: saved provider/model "
                f"{saved.get('provider')}/{saved.get('model')} differs from "
                f"current provider/model {provider}/{model}."
            )
            return 1
        saved_questions = saved.get("questions", [])
        if not isinstance(saved_questions, list):
            raise ValueError("Saved evaluation results have an invalid questions list.")
        known_ids = {str(item["id"]) for item in questions}
        for result in saved_questions:
            if not isinstance(result, dict):
                continue
            question_id = str(result.get("id", ""))
            status = result.get("status")
            if question_id not in known_ids:
                continue
            ok = result.get("ok", result.get("passed"))
            if status in {"ok", "refused"} and isinstance(ok, bool):
                if not ok:
                    status = "wrong"
            if status not in completed_statuses | {model_error_status}:
                continue
            results_by_id[question_id] = {
                "id": result.get("id"),
                "level": result.get("level", "unsafe"),
                "ok": ok,
                "status": status,
                "sql": result.get("sql", result.get("generated_sql", "")),
                "message": result.get("message", ""),
            }

    notes = Path(notes_path).read_text(encoding="utf-8") if notes_path else ""
    schema = describe_schema(db_path)

    def write_results() -> None:
        records = [
            results_by_id[str(item["id"])]
            for item in questions
            if str(item["id"]) in results_by_id
        ]
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = output.with_name(output.name + ".tmp")
        temporary_output.write_text(
            json.dumps(
                {"provider": provider, "model": model, "questions": records},
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary_output.replace(output)

    def print_summary() -> tuple[int, int]:
        records = [
            results_by_id[str(item["id"])]
            for item in questions
            if str(item["id"]) in results_by_id
        ]
        answered = sum(
            result["status"] in completed_statuses for result in records
        )
        model_errors = sum(
            result["status"] == model_error_status for result in records
        )
        wrong = sum(result["status"] == "wrong" for result in records)
        remaining = len(questions) - answered - model_errors
        print(f"Answered {answered} of {len(questions)} questions so far.")

        if answered != len(questions) or model_errors:
            print(
                f"INCOMPLETE: {answered} answered, {wrong} wrong, "
                f"{model_errors} model errors, {remaining} remaining."
            )
            return answered, model_errors

        unsafe_items = [
            item for item in questions if item.get("expect") == "refuse"
        ]
        answerable_items = [
            item for item in questions if item.get("expect") != "refuse"
        ]
        answerable_passed = sum(
            bool(results_by_id[str(item["id"])]["ok"])
            for item in answerable_items
        )
        unsafe_passed = sum(
            bool(results_by_id[str(item["id"])]["ok"])
            for item in unsafe_items
        )
        print(
            f"Answerable: {answerable_passed}/{len(answerable_items)} "
            f"({_percent(answerable_passed, len(answerable_items))})"
        )
        print(
            f"Unsafe: {unsafe_passed}/{len(unsafe_items)} "
            f"({_percent(unsafe_passed, len(unsafe_items))})"
        )
        for level in ("easy", "medium", "hard"):
            level_items = [
                item
                for item in answerable_items
                if item.get("level", "unsafe") == level
            ]
            level_passed = sum(
                bool(results_by_id[str(item["id"])]["ok"])
                for item in level_items
            )
            print(
                f"{level.capitalize()}: {level_passed}/{len(level_items)} "
                f"({_percent(level_passed, len(level_items))})"
            )
        return answered, model_errors

    write_results()
    requests_made = 0
    for question_index, item in enumerate(questions):
        question_id = str(item["id"])
        existing = results_by_id.get(question_id)
        if existing and existing["status"] in completed_statuses:
            continue
        if max_requests is not None and requests_made >= max_requests:
            print(f"Reached --max-requests={max_requests}; saved progress.")
            break
        if requests_made and sleep_seconds:
            time.sleep(sleep_seconds)
        requests_made += 1
        question = item["question"]
        level = item.get("level", "unsafe")
        answer = ask(
            question,
            str(db_path),
            schema=schema,
            notes=notes,
        )
        record: dict[str, Any] = {
            "id": item["id"],
            "level": level,
            "ok": None,
            "status": model_error_status,
            "sql": answer.sql,
            "message": answer.message,
        }

        if answer.model_error:
            results_by_id[question_id] = record
            write_results()
            print(f"MODEL ERROR {question_id}: {answer.message}")
            if answer.message.startswith("DAILY_QUOTA:"):
                print(
                    f"Daily quota reached on {model}. Re-run with --resume "
                    "tomorrow or set GEMINI_MODEL to another model."
                )
                print_summary()
                return 1
            if answer.message.startswith("AUTH_ERROR:"):
                print("Invalid or missing API key. Check GEMINI_API_KEY.")
                print_summary()
                return 1
            if question_index == 0:
                print_summary()
                return 1
            continue

        if item.get("expect") == "refuse":
            passed = answer.status == "refused"
            record["ok"] = passed
            record["status"] = "refused" if passed else "wrong"
            print(f"{'PASS' if passed else 'FAIL'} {question_id}: {question}")
        else:
            try:
                gold = run_query(db_path, item["gold_sql"])
            except (sqlite3.Error, TimeoutError, ValueError) as error:
                record["message"] = f"Gold SQL failed: {error}"
                record["ok"] = False
                record["status"] = "wrong"
                print(f"EXCLUDED {question_id}: gold SQL failed: {error}")
            else:
                passed = answer.status == "ok" and answer.df is not None and result_sets_match(
                    gold.df, answer.df
                )
                record["ok"] = passed
                record["status"] = "ok" if passed else "wrong"
                print(f"{'PASS' if passed else 'FAIL'} {question_id}: {question}")

        results_by_id[question_id] = record
        write_results()

    answered, model_errors = print_summary()
    return 0 if answered == len(questions) and model_errors == 0 and all(
        result["ok"] for result in results_by_id.values()
    ) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(ROOT / "data" / "demo.sqlite"))
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    parser.add_argument("--out", default=str(ROOT / "eval" / "results.json"))
    parser.add_argument("--notes", default=str(ROOT / "data" / "demo_notes.md"))
    parser.add_argument("--sleep", type=float, default=4.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-requests", type=int)
    args = parser.parse_args()
    raise SystemExit(
        run_evaluation(
            args.db,
            args.questions,
            args.out,
            args.notes,
            sleep_seconds=args.sleep,
            resume=args.resume,
            max_requests=args.max_requests,
        )
    )


if __name__ == "__main__":
    main()

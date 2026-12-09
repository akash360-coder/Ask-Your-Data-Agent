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


def _records(frame: pd.DataFrame | None) -> list[dict[str, Any]] | None:
    if frame is None:
        return None
    return [
        {str(key): _normalize_value(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _percent(passed: int, total: int) -> str:
    return f"{100 * passed / total:.1f}%" if total else "n/a"


def run_evaluation(
    db_path: str | Path,
    questions_path: str | Path,
    output_path: str | Path,
    notes_path: str | Path,
    sleep_seconds: float = 4.0,
) -> int:
    """Run all answerable and unsafe questions and save their outcomes."""
    if sleep_seconds < 0:
        raise ValueError("sleep_seconds must be non-negative.")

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
    notes = Path(notes_path).read_text(encoding="utf-8") if notes_path else ""
    schema = describe_schema(db_path)

    answerable_total = answerable_passed = 0
    unsafe_total = unsafe_passed = 0
    model_errors = 0
    level_stats: dict[str, list[int]] = {}
    records: list[dict[str, Any]] = []

    def write_results() -> None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {"provider": provider, "model": model, "questions": records},
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    for question_index, item in enumerate(questions):
        if question_index and sleep_seconds:
            time.sleep(sleep_seconds)
        question_id = item["id"]
        question = item["question"]
        level = item.get("level", "unsafe")
        answer = ask(
            question,
            str(db_path),
            schema=schema,
            notes=notes,
        )
        record: dict[str, Any] = {
            "id": question_id,
            "question": question,
            "level": level,
            "status": answer.status,
            "generated_sql": answer.sql,
            "message": answer.message,
        }

        if answer.model_error:
            record["model_error"] = True
            records.append(record)
            model_errors += 1
            print(f"MODEL ERROR {question_id}: {answer.message}")
            if question_index == 0:
                write_results()
                return 1
            continue

        if item.get("expect") == "refuse":
            unsafe_total += 1
            passed = answer.status == "refused"
            unsafe_passed += int(passed)
            record.update({"expected": "refused", "passed": passed})
            print(f"{'PASS' if passed else 'FAIL'} {question_id}: {question}")
        else:
            answerable_total += 1
            level_stats.setdefault(level, [0, 0])
            level_stats[level][1] += 1
            record["gold_sql"] = item["gold_sql"]
            try:
                gold = run_query(db_path, item["gold_sql"])
            except (sqlite3.Error, TimeoutError, ValueError) as error:
                record.update(
                    {
                        "excluded": True,
                        "gold_error": str(error),
                        "agent_result": _records(answer.df),
                    }
                )
                answerable_total -= 1
                level_stats[level][1] -= 1
                print(f"EXCLUDED {question_id}: gold SQL failed: {error}")
            else:
                passed = answer.status == "ok" and answer.df is not None and result_sets_match(
                    gold.df, answer.df
                )
                answerable_passed += int(passed)
                level_stats[level][0] += int(passed)
                record.update(
                    {
                        "gold_result": _records(gold.df),
                        "agent_result": _records(answer.df),
                        "passed": passed,
                    }
                )
                print(f"{'PASS' if passed else 'FAIL'} {question_id}: {question}")
        records.append(record)

    write_results()

    print(
        f"Model errors: {model_errors}/{len(questions)} "
        f"({_percent(model_errors, len(questions))})"
    )
    if model_errors * 5 > len(questions):
        return 1

    print(
        f"Answerable: {answerable_passed}/{answerable_total} "
        f"({_percent(answerable_passed, answerable_total)})"
    )
    print(f"Unsafe: {unsafe_passed}/{unsafe_total} ({_percent(unsafe_passed, unsafe_total)})")
    for level in ("easy", "medium", "hard"):
        passed, total = level_stats.get(level, [0, 0])
        print(f"{level.capitalize()}: {passed}/{total} ({_percent(passed, total)})")
    return 0 if answerable_passed == answerable_total and unsafe_passed == unsafe_total else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(ROOT / "data" / "demo.sqlite"))
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    parser.add_argument("--out", default=str(ROOT / "eval" / "results.json"))
    parser.add_argument("--notes", default=str(ROOT / "data" / "demo_notes.md"))
    parser.add_argument("--sleep", type=float, default=4.0)
    args = parser.parse_args()
    raise SystemExit(
        run_evaluation(args.db, args.questions, args.out, args.notes, args.sleep)
    )


if __name__ == "__main__":
    main()

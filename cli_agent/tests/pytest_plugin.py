import csv
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from agents.exceptions import ModelBehaviorError

# Accumulates run results for the entire test session.
_RUN_RESULTS: list[dict[str, Any]] = []


def get_error_columns(exc: Exception) -> dict[str, bool]:
    """Return error result columns for the given exception."""
    result: dict[str, bool] = {}
    message = str(exc)
    if isinstance(exc, ModelBehaviorError) and re.search(r"Tool\s+.*not\s+found", message):
        result["fail_tool_error"] = True
    return result


def merge_error_columns(result: dict[str, Any], exc: Exception) -> dict[str, Any]:
    """Merge error columns into the given result dictionary."""
    result.update(get_error_columns(exc))
    return result


def write_results_csv_md(results: list[dict[str, Any]], csv_path: Path, md_path: Path) -> None:
    """Write run ``results`` to CSV and Markdown reports."""
    fieldnames = sorted({key for result in results for key in result})
    with csv_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({name: result.get(name, "") for name in fieldnames})
    with md_path.open("w") as md_file:
        header = "|" + "|".join(fieldnames) + "|\n"
        separator = "|" + "|".join("---" for _ in fieldnames) + "|\n"
        md_file.write(header)
        md_file.write(separator)
        for result in results:
            row = "|" + "|".join(str(result.get(name, "")) for name in fieldnames) + "|\n"
            md_file.write(row)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Write aggregated run results at the end of the test session."""
    if not _RUN_RESULTS:
        return
    output_dir = Path("cli_agent/test_results")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_results_csv_md(_RUN_RESULTS, output_dir / "results.csv", output_dir / "results.md")


@contextmanager
def capture_test_results(
    request: pytest.FixtureRequest,
    test_id: str,
    test_type: str,
    llm_model: str,
    user_input: str,
) -> Iterator[dict[str, Any]]:
    """Context manager to collect run results for a test."""
    result: dict[str, Any] = {
        "test_id": test_id,
        "test_type": test_type,
        "model": llm_model,
        "input": user_input,
    }
    try:
        yield result
    except Exception as exc:
        merge_error_columns(result, exc)
        _RUN_RESULTS.append(result)
        raise
    else:
        _RUN_RESULTS.append(result)

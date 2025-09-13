import csv
from pathlib import Path

from agents.exceptions import ModelBehaviorError
from cli_agent.tests.pytest_plugin import (
    get_error_columns,
    merge_error_columns,
    write_results_csv_md,
)


def test_tool_not_found_error_flagged() -> None:
    exc = ModelBehaviorError("Tool   not   found in agent File Processor")
    columns = get_error_columns(exc)
    assert columns.get("fail_tool_error") is True


def test_unrelated_error_not_flagged() -> None:
    exc = RuntimeError("Tool unavailable")
    columns = get_error_columns(exc)
    assert "fail_tool_error" not in columns


def test_merge_error_columns_adds_to_results() -> None:
    result: dict[str, bool] = {}
    exc = ModelBehaviorError("Tool not found")
    merged = merge_error_columns(result, exc)
    assert merged is result
    assert result["fail_tool_error"] is True


def test_merge_error_columns_no_change_for_other_errors() -> None:
    result: dict[str, bool] = {"existing": True}
    exc = RuntimeError("Tool unavailable")
    merge_error_columns(result, exc)
    assert result == {"existing": True}


def test_fail_tool_error_column_in_reports(tmp_path: Path) -> None:
    result: dict[str, object] = {"id": 1}
    exc = ModelBehaviorError("Tool not found")
    merge_error_columns(result, exc)
    csv_path = tmp_path / "results.csv"
    md_path = tmp_path / "results.md"
    write_results_csv_md([result], csv_path, md_path)
    with csv_path.open() as csv_file:
        reader = csv.DictReader(csv_file)
        assert reader.fieldnames is not None
        assert "fail_tool_error" in reader.fieldnames
        row = next(reader)
        assert row["fail_tool_error"] == "True"
    md_lines = md_path.read_text().splitlines()
    headers = [h.strip() for h in md_lines[0].split("|") if h]
    assert "fail_tool_error" in headers
    values = [v.strip() for v in md_lines[2].split("|") if v]
    assert "True" in values

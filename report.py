"""Render a batch report as a table, Markdown, or a JSON file."""

from __future__ import annotations

import json
from pathlib import Path

from orchestrator import BatchReport

STATUS_MARK = {"success": "ok", "failed": "FAIL", "timeout": "TIME", "error": "ERR"}


def _short(value: object, limit: int = 48) -> str:
    text = "" if value is None else str(value).replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def render_table(report: BatchReport) -> str:
    rows = [
        ("TASK", "STATUS", "TRIES", "TIME", "DETAIL"),
    ]
    for result in report.results:
        detail = result.error if result.error else _short(json.dumps(result.output, ensure_ascii=False))
        rows.append(
            (
                result.task_id,
                STATUS_MARK.get(result.status, result.status),
                str(result.attempts),
                f"{result.duration:.2f}s",
                _short(detail),
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(5)]
    lines = []
    for index, row in enumerate(rows):
        line = "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
        lines.append(line.rstrip())
        if index == 0:
            lines.append("  ".join("-" * width for width in widths))
    header = (
        f"run {report.run_id}  |  {len(report.results)} tasks  |  "
        f"{report.succeeded} succeeded  |  {report.failed} not succeeded  |  "
        f"{report.duration:.2f}s  |  concurrency {report.max_concurrency}"
    )
    return "\n".join([header, "", *lines])


def render_markdown(report: BatchReport) -> str:
    lines = [
        f"# Batch run `{report.run_id}`",
        "",
        f"- Tasks: {len(report.results)}",
        f"- Succeeded: {report.succeeded}",
        f"- Not succeeded: {report.failed}",
        f"- Wall time: {report.duration:.2f}s",
        f"- Max concurrency: {report.max_concurrency}",
        "",
        "| Task | Status | Attempts | Time | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for result in report.results:
        detail = result.error if result.error else _short(json.dumps(result.output, ensure_ascii=False))
        lines.append(
            f"| `{result.task_id}` | {result.status} | {result.attempts} | "
            f"{result.duration:.2f}s | {_short(detail, 80)} |"
        )
    return "\n".join(lines) + "\n"


def write_summary(report: BatchReport, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return target

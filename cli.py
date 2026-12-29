#!/usr/bin/env python3
"""Command line interface for agent-orchestrator.

    python3 cli.py demo
    python3 cli.py run --batch examples/tasks.json
    python3 cli.py run --batch examples/tasks.json --concurrency 2 --log-dir logs
    python3 cli.py validate --batch examples/tasks.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agents import MockAgent, ShellAgent
from orchestrator import Orchestrator, Task, load_batch
from report import render_markdown, render_table, write_summary

DEMO_TASKS = [
    Task(id="fetch-orders", payload={"delay": 0.20}, timeout=5),
    Task(id="score-leads", payload={"delay": 0.35}, timeout=5),
    Task(id="retry-me", payload={"delay": 0.05, "fail_times": 2}, timeout=5,
         max_attempts=3, backoff=0.05),
    Task(id="slow-one", payload={"delay": 3.0}, timeout=0.3),
    Task(id="crashes", payload={"crash": True}, timeout=5),
    Task(id="write-report", payload={"delay": 0.10, "output": {"rows": 260}}, timeout=5),
]


def build_agent(spec: dict):
    kind = str(spec.get("type", "mock"))
    if kind == "mock":
        return MockAgent(delay=spec.get("delay"))
    if kind == "shell":
        return ShellAgent(
            command=spec.get("command", ""),
            allow_shell=bool(spec.get("allow_shell", False)),
            cwd=spec.get("cwd"),
            timeout=spec.get("timeout"),
        )
    raise SystemExit(f"unknown agent type {kind!r} (expected 'mock' or 'shell')")


def print_report(report, markdown_path: str | None) -> None:
    print(render_table(report))
    print()
    print(f"run directory: {report.run_dir}")
    print(f"summary:       {Path(report.run_dir) / 'summary.json'}")
    if markdown_path:
        target = Path(markdown_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_markdown(report), encoding="utf-8")
        print(f"markdown:      {target}")


def command_run(args: argparse.Namespace) -> int:
    meta, tasks = load_batch(args.batch)
    concurrency = args.concurrency or meta["concurrency"]
    agent = build_agent(meta.get("agent") or {"type": "mock"})
    orchestrator = Orchestrator(
        agent=agent,
        max_concurrency=concurrency,
        log_dir=args.log_dir,
        jitter=args.jitter,
    )
    report = orchestrator.run(tasks)
    print_report(report, args.markdown)
    return 0 if report.ok else 1


def command_demo(args: argparse.Namespace) -> int:
    orchestrator = Orchestrator(
        agent=MockAgent(), max_concurrency=args.concurrency, log_dir=args.log_dir
    )
    report = orchestrator.run(DEMO_TASKS)
    print_report(report, args.markdown)
    return 0 if report.ok else 1


def command_validate(args: argparse.Namespace) -> int:
    try:
        meta, tasks = load_batch(args.batch)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"invalid batch file: {exc}", file=sys.stderr)
        return 2
    print(f"batch {meta['name']!r}: {len(tasks)} tasks, concurrency {meta['concurrency']}")
    for task in tasks:
        print(
            f"  {task.id:<24} timeout={task.timeout:g}s attempts={task.max_attempts} "
            f"backoff={task.backoff:g}s"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-orchestrator",
        description="Run agent tasks in parallel with retries, timeouts and per-task logs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a batch file")
    run.add_argument("--batch", required=True, help="path to the batch JSON file")
    run.add_argument("--concurrency", type=int, default=None, help="override the batch value")
    run.add_argument("--log-dir", default="logs", help="where run directories are written")
    run.add_argument("--markdown", default=None, help="also write a Markdown report here")
    run.add_argument("--jitter", type=float, default=0.0, help="extra random retry delay (s)")
    run.set_defaults(func=command_run)

    demo = sub.add_parser("demo", help="run the built-in mock batch")
    demo.add_argument("--concurrency", type=int, default=3)
    demo.add_argument("--log-dir", default="logs")
    demo.add_argument("--markdown", default="demo-report.md")
    demo.set_defaults(func=command_demo)

    validate = sub.add_parser("validate", help="check a batch file without running it")
    validate.add_argument("--batch", required=True)
    validate.set_defaults(func=command_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

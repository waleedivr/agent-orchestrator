"""Run many agent tasks in parallel with retries, timeouts and a central log.

Standard library only. See README.md for the batch format and the CLI.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

SUCCESS = "success"
FAILED = "failed"
TIMEOUT = "timeout"
ERROR = "error"

_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]+")


class TaskError(Exception):
    """An expected task failure. Reported as status 'failed' and retried."""


class TaskCancelled(Exception):
    """Raised inside an agent when the task has run out of time."""


def _safe_name(value: str) -> str:
    cleaned = _SAFE_ID.sub("-", str(value)).strip("-.")
    return cleaned or "task"


@dataclass
class Task:
    """One unit of work handed to an agent."""

    id: str
    payload: dict[str, Any] = field(default_factory=dict)
    timeout: float = 30.0
    max_attempts: int = 1
    backoff: float = 0.5
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.id = str(self.id)
        if not self.id.strip():
            raise ValueError("task id must not be empty")
        if self.timeout <= 0:
            raise ValueError(f"task {self.id}: timeout must be > 0")
        if self.max_attempts < 1:
            raise ValueError(f"task {self.id}: max_attempts must be >= 1")
        if self.backoff < 0:
            raise ValueError(f"task {self.id}: backoff must be >= 0")
        if not isinstance(self.payload, dict):
            raise ValueError(f"task {self.id}: payload must be a JSON object")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        if not isinstance(data, dict):
            raise ValueError("each task must be a JSON object")
        if "id" not in data:
            raise ValueError("each task needs an 'id'")
        known = {"id", "payload", "timeout", "max_attempts", "backoff", "tags"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"task {data.get('id')!r}: unknown keys {sorted(unknown)}")
        return cls(**data)


@dataclass
class TaskContext:
    """What an agent gets besides the task: logging, cancellation, sleep."""

    task: Task
    attempt: int
    log_path: Path
    _stop: threading.Event

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    def log(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S", time.localtime())
        line = f"[{stamp}] attempt {self.attempt}: {message}\n"
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as handle:
                handle.write(line)

    def request_stop(self) -> None:
        self._stop.set()

    def check(self) -> None:
        """Raise TaskCancelled if the task ran out of time. Call between steps."""
        if self._stop.is_set():
            raise TaskCancelled(f"task {self.task.id} was cancelled")

    def sleep(self, seconds: float) -> None:
        """Sleep, but wake up immediately if the task is cancelled."""
        if self._stop.wait(seconds):
            raise TaskCancelled(f"task {self.task.id} was cancelled")


@dataclass
class AttemptResult:
    status: str
    duration: float
    output: Any = None
    error: str | None = None


@dataclass
class TaskResult:
    task_id: str
    status: str
    attempts: int
    duration: float
    output: Any = None
    error: str | None = None
    log_path: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    attempt_statuses: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == SUCCESS

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "attempts": self.attempts,
            "duration": round(self.duration, 4),
            "output": self.output,
            "error": self.error,
            "log_path": self.log_path,
            "attempt_statuses": self.attempt_statuses,
        }


@dataclass
class BatchReport:
    run_id: str
    results: list[TaskResult]
    max_concurrency: int
    started_at: float
    finished_at: float
    run_dir: str

    @property
    def duration(self) -> float:
        return self.finished_at - self.started_at

    def count(self, status: str) -> int:
        return sum(1 for result in self.results if result.status == status)

    @property
    def succeeded(self) -> int:
        return self.count(SUCCESS)

    @property
    def failed(self) -> int:
        return len(self.results) - self.succeeded

    @property
    def ok(self) -> bool:
        return self.failed == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "max_concurrency": self.max_concurrency,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration": round(self.duration, 4),
            "total": len(self.results),
            "succeeded": self.succeeded,
            "failed": self.failed,
            "status_counts": {
                status: self.count(status) for status in (SUCCESS, FAILED, TIMEOUT, ERROR)
            },
            "results": [result.to_dict() for result in self.results],
        }


class Agent:
    """Subclass this (or use agents.CallableAgent) to run real work."""

    name = "agent"

    def run(self, task: Task, ctx: TaskContext) -> Any:  # pragma: no cover - interface
        raise NotImplementedError


class Orchestrator:
    """Runs a batch of tasks against one agent, bounded by max_concurrency."""

    def __init__(
        self,
        agent: Agent,
        max_concurrency: int = 4,
        log_dir: str | Path = "logs",
        run_id: str | None = None,
        backoff_factor: float = 1.0,
        jitter: float = 0.0,
        rng: random.Random | None = None,
        on_event=None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.agent = agent
        self.max_concurrency = max_concurrency
        self.log_dir = Path(log_dir)
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.backoff_factor = backoff_factor
        self.jitter = jitter
        self.rng = rng or random.Random(0)
        self.on_event = on_event
        self._events_lock = threading.Lock()

    # -- public API ---------------------------------------------------------

    def run(self, tasks: Sequence[Task]) -> BatchReport:
        tasks = list(tasks)
        if not tasks:
            raise ValueError("no tasks to run")
        ids = [task.id for task in tasks]
        duplicates = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
        if duplicates:
            raise ValueError(f"duplicate task ids: {duplicates}")

        run_dir = self.log_dir / self.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        started_at = time.time()
        self._event({"event": "batch_start", "tasks": ids, "concurrency": self.max_concurrency})

        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            futures = [pool.submit(self._run_task, task, run_dir) for task in tasks]
            results = [future.result() for future in futures]

        report = BatchReport(
            run_id=self.run_id,
            results=results,
            max_concurrency=self.max_concurrency,
            started_at=started_at,
            finished_at=time.time(),
            run_dir=str(run_dir),
        )
        (run_dir / "summary.json").write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self._event(
            {
                "event": "batch_end",
                "succeeded": report.succeeded,
                "failed": report.failed,
                "duration": round(report.duration, 4),
            }
        )
        return report

    # -- internals ----------------------------------------------------------

    def _event(self, data: dict[str, Any]) -> None:
        record = {"ts": round(time.time(), 3), **data}
        if self.on_event is not None:
            self.on_event(record)
        path = self.log_dir / self.run_id / "run.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._events_lock:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _run_task(self, task: Task, run_dir: Path) -> TaskResult:
        log_path = run_dir / f"{_safe_name(task.id)}.log"
        log_path.write_text("", encoding="utf-8")
        started_at = time.time()
        attempt_statuses: list[str] = []
        last: AttemptResult | None = None

        for attempt in range(1, task.max_attempts + 1):
            self._event({"event": "attempt_start", "task": task.id, "attempt": attempt})
            last = self._attempt(task, attempt, log_path)
            attempt_statuses.append(last.status)
            self._event(
                {
                    "event": "attempt_end",
                    "task": task.id,
                    "attempt": attempt,
                    "status": last.status,
                    "duration": round(last.duration, 4),
                    "error": last.error,
                }
            )
            if last.status == SUCCESS:
                break
            if attempt < task.max_attempts:
                delay = self.backoff_factor * task.backoff * (2 ** (attempt - 1))
                if self.jitter:
                    delay += self.rng.uniform(0, self.jitter)
                if delay:
                    time.sleep(delay)

        assert last is not None
        return TaskResult(
            task_id=task.id,
            status=last.status,
            attempts=len(attempt_statuses),
            duration=time.time() - started_at,
            output=last.output,
            error=last.error,
            log_path=str(log_path),
            started_at=started_at,
            finished_at=time.time(),
            attempt_statuses=attempt_statuses,
        )

    def _attempt(self, task: Task, attempt: int, log_path: Path) -> AttemptResult:
        ctx = TaskContext(task, attempt, log_path, threading.Event())
        box: dict[str, Any] = {}

        def target() -> None:
            try:
                box["output"] = self.agent.run(task, ctx)
            except TaskCancelled as exc:
                box["error"] = exc
                box["cancelled"] = True
            except BaseException as exc:  # noqa: BLE001 - reported, never swallowed
                box["error"] = exc

        worker = threading.Thread(
            target=target, name=f"task-{_safe_name(task.id)}-a{attempt}", daemon=True
        )
        started = time.time()
        worker.start()
        worker.join(task.timeout)
        duration = time.time() - started

        if worker.is_alive():
            ctx.request_stop()
            message = f"timed out after {task.timeout:g}s"
            ctx.log(message)
            return AttemptResult(status=TIMEOUT, duration=duration, error=message)

        error = box.get("error")
        if error is None:
            ctx.log("done")
            return AttemptResult(status=SUCCESS, duration=duration, output=box.get("output"))

        if isinstance(error, TaskError):
            status = FAILED
        elif box.get("cancelled") or isinstance(error, TaskCancelled):
            status = TIMEOUT
        else:
            status = ERROR
        message = f"{type(error).__name__}: {error}"
        ctx.log(f"failed: {message}")
        return AttemptResult(status=status, duration=duration, error=message)


def load_batch(path: str | Path) -> tuple[dict[str, Any], list[Task]]:
    """Read a batch file: {"agent": {...}, "concurrency": N, "tasks": [...]}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("batch file must contain a JSON object")
    tasks_raw = data.get("tasks")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise ValueError("batch file needs a non-empty 'tasks' list")
    tasks = [Task.from_dict(item) for item in tasks_raw]
    concurrency = int(data.get("concurrency", 4))
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    meta = {"name": data.get("name", Path(path).stem), "concurrency": concurrency,
            "agent": data.get("agent", {"type": "mock"})}
    return meta, tasks

"""Agent implementations: a deterministic mock, a shell command agent, and a callback."""

from __future__ import annotations

import subprocess
import threading
from typing import Any, Callable

from orchestrator import Agent, Task, TaskContext, TaskError


class MockAgent(Agent):
    """Deterministic stand-in so the orchestrator runs with no keys and no network.

    Payload keys it understands:
        delay       seconds of simulated work (default 0.05)
        fail_times  number of first attempts that fail (default 0)
        output      value to return on success (default {"ok": True, "task": <id>})
        crash       when true, raise a real exception instead of a task failure
    """

    name = "mock"

    def __init__(self, delay: float | None = None) -> None:
        self._lock = threading.Lock()
        self._attempts: dict[str, int] = {}
        self.default_delay = delay
        # concurrency instrumentation, useful in tests and demos
        self.active = 0
        self.peak_active = 0
        self.calls = 0

    def _next_attempt(self, task_id: str) -> int:
        with self._lock:
            self._attempts[task_id] = self._attempts.get(task_id, 0) + 1
            self.calls += 1
            return self._attempts[task_id]

    def run(self, task: Task, ctx: TaskContext) -> Any:
        attempt = self._next_attempt(task.id)
        with self._lock:
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
        try:
            payload = task.payload or {}
            delay = float(payload.get("delay", self.default_delay if self.default_delay is not None else 0.05))
            ctx.log(f"mock start (attempt {attempt}, delay {delay:g}s)")
            ctx.sleep(delay)
            ctx.check()
            fail_times = int(payload.get("fail_times", 0))
            if attempt <= fail_times:
                raise TaskError(f"simulated failure on attempt {attempt} of {fail_times}")
            if payload.get("crash"):
                raise RuntimeError("simulated crash")
            return payload.get("output", {"ok": True, "task": task.id, "attempt": attempt})
        finally:
            with self._lock:
                self.active -= 1


class CallableAgent(Agent):
    """Wrap a function ``fn(task, ctx) -> output`` as an agent."""

    name = "callable"

    def __init__(self, fn: Callable[[Task, TaskContext], Any], name: str = "callable") -> None:
        self.fn = fn
        self.name = name

    def run(self, task: Task, ctx: TaskContext) -> Any:
        return self.fn(task, ctx)


class ShellAgent(Agent):
    """Run a shell command per task and use its stdout as the output.

    Disabled unless ``allow_shell=True`` is passed explicitly: running shell commands
    from a batch file is a decision the caller has to make on purpose.
    """

    name = "shell"

    def __init__(self, command: str, allow_shell: bool = False, cwd: str | None = None,
                 timeout: float | None = None) -> None:
        if not allow_shell:
            raise PermissionError("ShellAgent requires allow_shell=True")
        if not command.strip():
            raise ValueError("command must not be empty")
        self.command = command
        self.cwd = cwd
        self.timeout = timeout

    def render(self, task: Task) -> str:
        values = {"id": task.id, **task.payload}
        try:
            return self.command.format(**values)
        except KeyError as exc:
            raise TaskError(f"command placeholder {exc} is missing from the payload") from exc

    def run(self, task: Task, ctx: TaskContext) -> Any:
        command = self.render(task)
        ctx.log(f"$ {command}")
        completed = subprocess.run(
            command,
            shell=True,
            cwd=self.cwd,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if completed.returncode != 0:
            raise TaskError(
                f"command exited {completed.returncode}: {completed.stderr.strip()[:500]}"
            )
        return {"stdout": completed.stdout.strip(), "returncode": completed.returncode}

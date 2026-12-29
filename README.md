# agent-orchestrator

Run many agent tasks in parallel from one command, with a concurrency limit, retries,
per-task timeouts, a separate log per task and one summary for the whole batch.

Python 3.9+, standard library only. No API keys needed to try it: a deterministic mock
agent is built in, so you can see the whole flow before you connect a real model.

```
run 20261230-002218-4c1bfb  |  6 tasks  |  4 succeeded  |  2 not succeeded  |  0.53s  |  concurrency 3

TASK          STATUS  TRIES  TIME   DETAIL
------------  ------  -----  -----  ------------------------------------------------
fetch-orders  ok      1      0.20s  {"ok": true, "task": "fetch-orders", "attempt": 1}
score-leads   ok      1      0.35s  {"ok": true, "task": "score-leads", "attempt": 1}
retry-me      ok      3      0.31s  {"ok": true, "task": "retry-me", "attempt": 3}
slow-one      TIME    1      0.30s  timed out after 0.3s
crashes       ERR     1      0.05s  RuntimeError: simulated crash
write-report  ok      1      0.10s  {"rows": 260}
```

## Why

When one agent task takes a minute and you have forty of them, running them one after
another wastes an afternoon, and running them all at once gets you rate limited. This
tool gives you the middle: a bounded pool, retries that back off, a hard deadline per
task, and a log you can read afterwards to see which task failed and why.

## Quickstart

```bash
git clone https://github.com/waleedivr/agent-orchestrator.git
cd agent-orchestrator
python3 cli.py demo
```

`demo` runs six mock tasks: two normal, one that fails twice and succeeds on the third
attempt, one that times out, one that crashes, one with custom output. It writes
`logs/<run-id>/` and `demo-report.md`.

Run a batch file:

```bash
python3 cli.py run --batch examples/tasks.json --concurrency 2 --markdown report.md
```

Check a batch file without running it:

```bash
python3 cli.py validate --batch examples/tasks.json
```

## Batch file format

```json
{
  "name": "nightly-enrichment",
  "concurrency": 3,
  "agent": {"type": "mock"},
  "tasks": [
    {"id": "fetch-orders", "payload": {"delay": 0.4}, "timeout": 10},
    {"id": "flaky-export", "payload": {"delay": 0.1, "fail_times": 2},
     "timeout": 10, "max_attempts": 3, "backoff": 0.2, "tags": ["export"]}
  ]
}
```

| Field | Meaning |
| --- | --- |
| `id` | Unique task id. Required. Also the log file name (unsafe characters become `-`). |
| `payload` | JSON object handed to the agent. Anything you like. |
| `timeout` | Seconds for one attempt. Default 30. |
| `max_attempts` | Total attempts including the first. Default 1 (no retry). |
| `backoff` | Base delay between attempts in seconds, doubled each time. Default 0.5. |
| `tags` | Free-form labels, carried through to the report. |

Unknown keys are rejected, so a typo in the batch file fails before anything runs.

`concurrency` can be overridden with `--concurrency`. `--jitter N` adds up to N seconds of
random delay to each retry, which helps when many tasks hit the same rate-limited API.

## Connecting a real agent

Three ways, in order of effort.

**1. Subclass `Agent`:**

```python
from orchestrator import Agent, Orchestrator, Task, TaskContext

class LlmAgent(Agent):
    name = "llm"

    def __init__(self, client):
        self.client = client

    def run(self, task: Task, ctx: TaskContext):
        ctx.log(f"asking the model: {task.payload['prompt'][:60]}")
        ctx.check()                      # stop early if the deadline passed
        answer = self.client.complete(task.payload["prompt"])
        return {"answer": answer}

report = Orchestrator(LlmAgent(client), max_concurrency=4, log_dir="logs").run(tasks)
```

**2. Wrap a function** with `agents.CallableAgent(fn)` where `fn(task, ctx)` returns any
JSON-serialisable value.

**3. Run a command** with `agents.ShellAgent("my-agent --input {path}", allow_shell=True)`.
It is opt-in on purpose: `allow_shell=True` is the only way to let a batch file run shell
commands, and placeholders come from the task payload (`{id}`, `{path}`, ...). A non-zero
exit code is a task failure and gets retried.

Raise `orchestrator.TaskError` for an expected failure (bad input, API said no) and any
other exception for a bug. Both are retried while attempts remain; the report keeps them
apart as `failed` and `error`.

## Timeouts

Each attempt runs on its own thread and the orchestrator waits `timeout` seconds for it.
Python cannot kill a thread, so a timed-out attempt is marked `timeout` immediately and
the agent is told to stop through its context: `ctx.check()` raises `TaskCancelled` at the
next checkpoint, and `ctx.sleep()` returns early. An agent that ignores both keeps running
in the background until it finishes on its own, which is why the convention is to call
`ctx.check()` between steps and use `ctx.sleep()` instead of `time.sleep()`.

## Logs

Every run gets its own directory:

```
logs/20261230-002218-4c1bfb/
├── run.jsonl        one JSON event per line: batch start, attempt start/end, batch end
├── summary.json     the full report: statuses, durations, outputs, errors
├── fetch-orders.log per-task log, timestamped lines from ctx.log()
└── ...
```

`run.jsonl` is the one place to see the whole run in order, including which attempts
retried. `summary.json` is what you feed into a dashboard or a CI check.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Every task succeeded |
| 1 | At least one task failed, errored or timed out |
| 2 | The batch file is invalid |

That makes `python3 cli.py run --batch nightly.json` usable directly as a CI step.

## Layout

```
orchestrator.py         Task, TaskContext, Agent, Orchestrator, load_batch
agents.py               MockAgent, CallableAgent, ShellAgent
report.py               terminal table, Markdown report, summary writer
cli.py                  run / demo / validate
examples/tasks.json     a working batch file
tests/                  24 unit tests
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

They cover the concurrency bound, retry and backoff behaviour, timeouts, error
classification, log and summary writing, batch validation and the report renderers.

## Limits

- One process, one machine. There is no distributed queue; for that use a real queue.
- No cancellation of the whole batch from outside; Ctrl-C stops the process.
- Retries repeat the same task. If your tasks are not idempotent, keep `max_attempts` at 1.

## License

MIT - see [LICENSE](LICENSE).

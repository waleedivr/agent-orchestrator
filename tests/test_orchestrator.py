"""Tests for agent-orchestrator. Run with: python3 -m unittest discover -s tests"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import CallableAgent, MockAgent, ShellAgent  # noqa: E402
from orchestrator import (  # noqa: E402
    ERROR,
    FAILED,
    SUCCESS,
    TIMEOUT,
    Orchestrator,
    Task,
    TaskError,
    load_batch,
)
from report import render_markdown, render_table, write_summary  # noqa: E402


class TaskValidationTests(unittest.TestCase):
    def test_rejects_bad_timeout(self):
        with self.assertRaises(ValueError):
            Task(id="x", timeout=0)

    def test_rejects_bad_attempts(self):
        with self.assertRaises(ValueError):
            Task(id="x", max_attempts=0)

    def test_rejects_empty_id(self):
        with self.assertRaises(ValueError):
            Task(id="   ")

    def test_rejects_non_object_payload(self):
        with self.assertRaises(ValueError):
            Task(id="x", payload=["not", "an", "object"])

    def test_from_dict_rejects_unknown_keys(self):
        with self.assertRaises(ValueError):
            Task.from_dict({"id": "x", "typo": 1})

    def test_from_dict_requires_id(self):
        with self.assertRaises(ValueError):
            Task.from_dict({"payload": {}})


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log_dir = Path(self.tmp.name) / "logs"

    def run_tasks(self, tasks, agent=None, concurrency=4):
        orchestrator = Orchestrator(
            agent=agent or MockAgent(), max_concurrency=concurrency, log_dir=self.log_dir
        )
        return orchestrator.run(tasks)

    def test_success_and_order(self):
        tasks = [Task(id=f"t{i}", payload={"delay": 0.01}) for i in range(5)]
        report = self.run_tasks(tasks, concurrency=3)
        self.assertEqual([r.task_id for r in report.results], [t.id for t in tasks])
        self.assertTrue(all(r.status == SUCCESS for r in report.results))
        self.assertEqual(report.succeeded, 5)
        self.assertEqual(report.failed, 0)
        self.assertTrue(report.ok)

    def test_concurrency_is_bounded(self):
        agent = MockAgent()
        tasks = [Task(id=f"t{i}", payload={"delay": 0.15}) for i in range(9)]
        started = time.time()
        report = self.run_tasks(tasks, agent=agent, concurrency=3)
        elapsed = time.time() - started
        self.assertTrue(all(r.status == SUCCESS for r in report.results))
        self.assertLessEqual(agent.peak_active, 3)
        self.assertEqual(agent.peak_active, 3, "expected the pool to fill all three slots")
        self.assertGreaterEqual(elapsed, 0.45)

    def test_retry_then_success(self):
        task = Task(id="flaky", payload={"delay": 0.01, "fail_times": 2},
                    max_attempts=3, backoff=0.01)
        report = self.run_tasks([task])
        result = report.results[0]
        self.assertEqual(result.status, SUCCESS)
        self.assertEqual(result.attempts, 3)
        self.assertEqual(result.attempt_statuses, [FAILED, FAILED, SUCCESS])

    def test_retries_are_bounded(self):
        task = Task(id="always-fails", payload={"delay": 0.01, "fail_times": 99},
                    max_attempts=2, backoff=0.01)
        result = self.run_tasks([task]).results[0]
        self.assertEqual(result.status, FAILED)
        self.assertEqual(result.attempts, 2)
        self.assertIn("simulated failure", result.error)

    def test_timeout_is_reported(self):
        task = Task(id="slow", payload={"delay": 5}, timeout=0.2)
        started = time.time()
        result = self.run_tasks([task]).results[0]
        self.assertEqual(result.status, TIMEOUT)
        self.assertLess(time.time() - started, 2.0)
        self.assertIn("timed out", result.error)

    def test_unexpected_exception_is_error(self):
        task = Task(id="boom", payload={"crash": True})
        result = self.run_tasks([task]).results[0]
        self.assertEqual(result.status, ERROR)
        self.assertIn("RuntimeError", result.error)

    def test_logs_and_summary_written(self):
        tasks = [Task(id="a b/c", payload={"delay": 0.01})]
        report = self.run_tasks(tasks)
        log_path = Path(report.results[0].log_path)
        self.assertTrue(log_path.exists())
        self.assertIn("attempt 1", log_path.read_text(encoding="utf-8"))
        summary = json.loads((Path(report.run_dir) / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["total"], 1)
        self.assertEqual(summary["succeeded"], 1)
        events = (Path(report.run_dir) / "run.jsonl").read_text(encoding="utf-8").splitlines()
        kinds = [json.loads(line)["event"] for line in events]
        self.assertIn("batch_start", kinds)
        self.assertIn("attempt_end", kinds)
        self.assertEqual(kinds[-1], "batch_end")

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            self.run_tasks([Task(id="same"), Task(id="same")])

    def test_empty_batch_rejected(self):
        with self.assertRaises(ValueError):
            self.run_tasks([])

    def test_callable_agent(self):
        def work(task, ctx):
            ctx.log("working")
            ctx.check()
            return {"echo": task.payload["value"]}

        agent = CallableAgent(work)
        result = self.run_tasks([Task(id="c", payload={"value": 7})], agent=agent).results[0]
        self.assertEqual(result.status, SUCCESS)
        self.assertEqual(result.output, {"echo": 7})

    def test_shell_agent_requires_opt_in(self):
        with self.assertRaises(PermissionError):
            ShellAgent(command="echo hi")

    def test_shell_agent_success_and_failure(self):
        ok = ShellAgent(command="python3 -c \"print('{name}')\"", allow_shell=True)
        result = self.run_tasks([Task(id="s", payload={"name": "waleed"})], agent=ok).results[0]
        self.assertEqual(result.status, SUCCESS)
        self.assertEqual(result.output["stdout"], "waleed")

        bad = ShellAgent(command="python3 -c \"import sys; sys.exit(3)\"", allow_shell=True)
        result = self.run_tasks([Task(id="s2")], agent=bad).results[0]
        self.assertEqual(result.status, FAILED)
        self.assertIn("exited 3", result.error)

    def test_missing_placeholder_is_task_failure(self):
        agent = ShellAgent(command="echo {missing}", allow_shell=True)
        result = self.run_tasks([Task(id="m")], agent=agent).results[0]
        self.assertEqual(result.status, FAILED)
        self.assertIn("missing", result.error)


class BatchFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, payload) -> Path:
        path = Path(self.tmp.name) / "batch.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_loads_valid_batch(self):
        path = self.write({"name": "b", "concurrency": 2,
                           "tasks": [{"id": "one", "payload": {"a": 1}}]})
        meta, tasks = load_batch(path)
        self.assertEqual(meta["name"], "b")
        self.assertEqual(meta["concurrency"], 2)
        self.assertEqual(tasks[0].id, "one")

    def test_rejects_empty_task_list(self):
        with self.assertRaises(ValueError):
            load_batch(self.write({"tasks": []}))

    def test_rejects_missing_tasks_key(self):
        with self.assertRaises(ValueError):
            load_batch(self.write({"name": "b"}))

    def test_example_file_is_valid(self):
        meta, tasks = load_batch(Path(__file__).resolve().parent.parent / "examples" / "tasks.json")
        self.assertEqual(len(tasks), 5)
        self.assertGreaterEqual(meta["concurrency"], 1)


class ReportTests(unittest.TestCase):
    def test_table_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            orchestrator = Orchestrator(MockAgent(), max_concurrency=2, log_dir=tmp)
            report = orchestrator.run([
                Task(id="good", payload={"delay": 0.01}),
                Task(id="bad", payload={"delay": 0.01, "fail_times": 5}),
            ])
            table = render_table(report)
            self.assertIn("good", table)
            self.assertIn("FAIL", table)
            markdown = render_markdown(report)
            self.assertIn("| Task | Status |", markdown)
            self.assertIn("`bad`", markdown)
            target = write_summary(report, Path(tmp) / "out" / "summary.json")
            self.assertTrue(target.exists())
            self.assertEqual(json.loads(target.read_text())["failed"], 1)


if __name__ == "__main__":
    unittest.main()

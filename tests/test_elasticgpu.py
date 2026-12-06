import asyncio
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from textual.widgets import DataTable, Static

from api import create_app
from manager import DevicePolicy, Benchmark, ControlError, Manager, Policy, read_gpus
from tui import ElasticGPU

GPU = "GPU-82a915b4-fb9a-47e8-aa09-c1a30150c220"
TOKEN = "cpu-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def observation(pids=()):
    return [{
        "uuid": GPU, "index": 0, "name": "Mock GPU", "utilization_pct": 12,
        "memory_used_mib": 32, "memory_total_mib": 4096, "temperature_c": 45,
        "pids": list(pids), "mig_enabled": False,
    }]


class Fixture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.gpus = observation()
        self.processes = []
        self.addCleanup(self.cleanup_processes)

    def cleanup_processes(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
                process.wait()

    def launch(self, command, **kwargs):
        self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(kwargs["env"]["ELASTICGPU_GPU_UUID"], GPU)
        self.assertIn("worker.py", command[2])
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"], **kwargs,
        )
        self.processes.append(process)
        return process

    def manager(self, allow=True, monitor=None, launch=None):
        return Manager(
            Policy(allowed_gpu_uuids=[GPU] if allow else [], monitor_interval_seconds=10),
            self.base / "state", self.base / "logs", monitor or (lambda: self.gpus),
            launch or self.launch,
        )

    def start(self, manager):
        return manager.start(Benchmark(gpu="0", kind="compute"))

    def test_monitor_samples_without_any_clients(self):
        sampled_again = threading.Event()
        count = 0

        def monitor():
            nonlocal count
            count += 1
            if count >= 2:
                sampled_again.set()
            return observation()

        manager = self.manager(monitor=monitor)
        manager.policy.monitor_interval_seconds = 0.25
        manager.open()
        self.addCleanup(manager.close)
        self.assertTrue(sampled_again.wait(timeout=5))
        with manager.guard:
            before = count
            self.assertEqual(manager.health()["gpus"], 1)
            self.assertIsNotNone(manager.health()["last_sample_at"])
            self.assertEqual(manager.inventory("0")["uuid"], GPU)
            self.assertEqual(count, before)

    def test_external_process_gets_priority(self):
        manager = self.manager()
        manager.open()
        self.addCleanup(manager.close)
        foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.processes.append(foreign)
        task = self.start(manager)
        owned = self.processes[-1]
        self.gpus = observation((foreign.pid, task["pid"]))
        with manager.guard:
            manager.tick()
        self.assertIsNotNone(owned.poll())
        self.assertIsNone(foreign.poll())
        self.assertEqual(manager.tasks()[0]["reason"], "external GPU process detected")
        with self.assertRaisesRegex(ControlError, "external process"):
            self.start(manager)
        self.assertEqual(len(self.processes), 2)

    def test_handoff_persists_and_checks_driver(self):
        manager = self.manager()
        manager.open()
        try:
            task = self.start(manager)
            self.gpus = observation((task["pid"],))
            manager.stop(task["id"])
            with patch("manager.RELEASE_VERIFY_SECONDS", 0):
                with self.assertRaisesRegex(ControlError, "verify driver"):
                    manager.release("0", "slurm-123")
            self.assertIsNotNone(self.processes[-1].poll())
            self.assertTrue(manager.inventory("0")["locked"])
            self.gpus = observation()
            self.assertTrue(manager.release("0", "slurm-123")["verified"])
        finally:
            manager.close()
        restarted = self.manager()
        restarted.open()
        self.addCleanup(restarted.close)
        with self.assertRaisesRegex(ControlError, "locked"):
            self.start(restarted)
        with self.assertRaisesRegex(ControlError, "another owner"):
            restarted.unlock("0", "slurm-456")
        self.assertFalse(restarted.unlock("0", "slurm-123")["locked"])

    def test_stop_escalates_to_sigkill(self):
        ready = self.base / "ready"

        def uncooperative(_command, **kwargs):
            process = subprocess.Popen(
                [sys.executable, "-c",
                 "import pathlib,signal,sys,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                 "pathlib.Path(sys.argv[1]).touch(); time.sleep(60)", str(ready)], **kwargs,
            )
            self.processes.append(process)
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(ready.exists())
            return process

        manager = self.manager(launch=uncooperative)
        manager.open()
        self.addCleanup(manager.close)
        task = self.start(manager)
        self.assertEqual(manager.stop(task["id"])["exit_code"], -signal.SIGKILL)

    def test_monitor_failure_and_shutdown_stop_workers(self):
        manager = self.manager()
        manager.open()
        try:
            self.start(manager)
            manager.monitor = lambda: (_ for _ in ()).throw(FileNotFoundError("mock"))
            with manager.guard:
                manager.tick()
            self.assertIsNotNone(self.processes[-1].poll())
            manager.monitor = observation
            self.start(manager)
        finally:
            manager.close()
        self.assertIsNotNone(self.processes[-1].poll())

    def test_limits_global_lock_and_deadline(self):
        manager = self.manager()
        manager.open()
        self.addCleanup(manager.close)
        for limits in ({"seconds": 61}, {"steps": 101}, {"budget_mib": 1025}):
            with self.assertRaisesRegex(ControlError, "exceeds policy"):
                manager.start(Benchmark(gpu="0", kind="compute", **limits))
        manager.release(None, "scheduler")
        with self.assertRaisesRegex(ControlError, "locked"):
            self.start(manager)
        manager.unlock(None, "scheduler")
        self.start(manager)
        with manager.guard:
            manager.active[GPU].deadline = 0
            manager.tick()
        self.assertEqual(manager.tasks()[0]["reason"], "time limit")
        self.assertEqual(len(self.processes), 1)

    def test_api_and_monitor_stream(self):
        manager = self.manager(allow=False)
        with TestClient(create_app(manager, token=TOKEN)) as client:
            for route in ("/docs", "/redoc", "/openapi.json"):
                self.assertEqual(client.get(route).status_code, 404)
            self.assertEqual(client.get("/api/v1/gpus").status_code, 401)
            self.assertEqual(client.get("/api/v1/gpus", headers=AUTH).json()[0]["uuid"], GPU)
            self.assertEqual(client.post(
                "/api/v1/tasks/start", headers=AUTH,
                json={"gpu": "0", "kind": "compute"},
            ).status_code, 403)
            manager.policy.allowed_gpu_uuids = [GPU]
            started = client.post("/api/v1/tasks/start", headers=AUTH,
                                  json={"gpu": "0", "kind": "compute"})
            self.assertEqual(started.status_code, 201, started.text)
            self.assertEqual(started.json()["request"]["kind"], "compute")
            release = client.post("/api/v1/gpus/0/release", headers=AUTH, json={})
            self.assertEqual(release.status_code, 200, release.text)
            self.assertTrue(release.json()["verified"])
            with client.websocket_connect("/api/v1/monitor", headers=AUTH) as stream:
                self.assertTrue(stream.receive_json()["gpus"][0]["locked"])

    def test_nvidia_csv(self):
        gpu_csv = f'0, {GPU}, "GPU, example", 14, 25, 4096, 44, [N/A]\n'
        with patch("manager.subprocess.run") as run:
            run.side_effect = [
                subprocess.CompletedProcess([], 0, gpu_csv),
                subprocess.CompletedProcess([], 0, f"{GPU}, 123, python, 25\n"),
            ]
            gpu = read_gpus()[0]
        self.assertEqual(gpu["name"], "GPU, example")
        self.assertEqual(gpu["pids"], [123])

    def test_tui_mock_refresh_and_handoff(self):
        gpu = self.manager().describe(observation()[0])

        class MockClient:
            url = "http://127.0.0.1:8765"

            def __init__(self):
                self.operations = []

            def call(self, path):
                return {"gpus": [gpu], "tasks": [], "policies": {}, "logs": []}[path]

            def handoff(self, operation, gpu, owner):
                self.operations.append((operation, gpu, owner))
                return {"gpu": gpu}

        async def run_tui():
            from textual.widgets import Input

            client = MockClient()
            app = ElasticGPU(client, 10)
            async with app.run_test(size=(110, 35)) as pilot:
                await app.workers.wait_for_complete()
                self.assertEqual(app.query_one("#gpus", DataTable).row_count, 1)
                self.assertIn("Connected", str(app.query_one("#connection", Static).render()))
                app.query_one("#lock-gpu", Input).value = "0"
                self.assertTrue(await pilot.click("#release"))
                await pilot.pause()
                await app.workers.wait_for_complete()
                self.assertEqual(client.operations, [("release", "0", "operator")])

        asyncio.run(run_tui())

    @unittest.skipUnless(hasattr(os, "pidfd_open"), "Linux pidfd support")
    def test_worker_lifetime_timer_without_importing_torch(self):
        process = subprocess.Popen([
            sys.executable, "-c",
            "import os,time; from worker import arm_lifetime; "
            "arm_lifetime(os.getppid(), 0.1); time.sleep(60)",
        ])
        self.processes.append(process)
        self.assertEqual(process.wait(timeout=5), -signal.SIGALRM)

    @unittest.skipUnless(hasattr(os, "pidfd_open"), "Linux pidfd support")
    def test_worker_exits_when_its_manager_exits(self):
        worker_code = (
            "import os,time; from worker import arm_lifetime; "
            "arm_lifetime(os.getppid(), 10); print('ready', flush=True); time.sleep(60)"
        )
        parent_code = (
            "import subprocess,sys; "
            "child = subprocess.Popen([sys.executable, '-c', sys.argv[1]], stdout=subprocess.PIPE); "
            "assert child.stdout.readline().strip() == b'ready'; print(child.pid, flush=True)"
        )
        parent = subprocess.run(
            [sys.executable, "-c", parent_code, worker_code],
            check=True, capture_output=True, text=True, timeout=5,
        )
        worker_pid = int(parent.stdout)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                status = Path(f"/proc/{worker_pid}/stat").read_text()
            except (FileNotFoundError, ProcessLookupError):
                return
            if status.rsplit(")", 1)[1].split()[0] == "Z":
                return
            time.sleep(0.02)
        self.fail("CPU worker did not exit when its manager exited")

    def test_shared_gpu_pressure(self):
        manager = self.manager()
        manager.policy.shared_gpu = True
        previous = observation()[0]
        previous["processes"] = [{"pid": 42, "name": "external", "memory_used_mib": 100}]
        current = {**previous, "processes": [
            {"pid": 42, "name": "external", "memory_used_mib": 1300}
        ]}
        self.assertEqual(manager.pressure_reason(current, previous, 99),
                         "external GPU memory grew rapidly")
        current = {**previous, "memory_used_mib": 3900}
        self.assertEqual(manager.pressure_reason(current, previous, 99),
                         "GPU memory protection threshold")
        current = {**previous, "utilization_pct": 90}
        self.assertEqual(manager.pressure_reason(current, previous, 99),
                         "GPU utilization rose rapidly with external processes")
        self.assertIsNone(manager.pressure_reason(previous, previous, 99))

    def test_automatic_sharing_cooldown_and_persistence(self):
        manager = self.manager()
        manager.policy.shared_gpu = True
        self.gpus[0]["processes"] = [
            {"pid": 42, "name": "external", "memory_used_mib": 100}
        ]
        self.gpus[0]["pids"] = [42]
        manager.open()
        try:
            policy = DevicePolicy(mode="auto", idle_seconds=1, cooldown_seconds=1)
            manager.set_device_policy("0", policy)
            manager.schedule()
            self.assertEqual(len(self.processes), 0)
            manager.idle_since[GPU] = time.monotonic() - 2
            manager.schedule()
            self.assertEqual(len(self.processes), 1)
            self.assertIsNone(self.processes[0].poll())
            self.gpus = [{**self.gpus[0], "processes": [
                {"pid": 42, "name": "external", "memory_used_mib": 2000}
            ]}]
            with manager.guard:
                manager.tick()
            self.assertIsNotNone(self.processes[0].poll())
            self.assertIn("grew rapidly", manager.tasks()[0]["reason"])
            manager.schedule()
            self.assertEqual(len(self.processes), 1)
            manager.set_device_policy("0", DevicePolicy(mode="monitor"))
        finally:
            manager.close()
        restored = self.manager()
        restored.open()
        try:
            self.assertEqual(restored.policy.devices[GPU].mode, "monitor")
            self.assertTrue(restored.policy.shared_gpu)
        finally:
            restored.close()

    def test_tui_mode_switch_and_start_once(self):
        from textual.widgets import Button, Input, Select, TabbedContent, TabPane

        state = self.manager().describe(observation()[0])
        state["device_policy"]["idle_seconds"] = 321.0

        class MockClient:
            url = "http://127.0.0.1:8766"

            def __init__(self):
                self.starts = []
                self.stops = []

            def stop(self, task_id):
                self.stops.append(task_id)
                return {"id": task_id}

            def call(self, path, payload=None):
                if path == "gpus/0":
                    return state
                if path == "gpus/0/policy":
                    state["device_policy"] = dict(payload)
                    return payload
                if path == "tasks/start":
                    self.starts.append(payload)
                    return {"id": "mock-task"}
                return {"gpus": [state], "tasks": [], "logs": [], "policies": {"max_seconds": 3600}}[path]

        async def check():
            client = MockClient()
            app = ElasticGPU(client, 10)
            async with app.run_test(size=(110, 35)) as pilot:
                await app.workers.wait_for_complete()

                async def click_button(selector):
                    button = app.query_one(selector, Button)
                    pane = next(p for p in button.ancestors if isinstance(p, TabPane))
                    await pilot.click(app.query_one(TabbedContent).get_tab(pane.id))
                    await pilot.pause()
                    button.scroll_visible(animate=False)
                    await pilot.pause(0.5)
                    self.assertTrue(await pilot.click(selector), f"{selector}: {button.region}, pane={pane.id}, active={app.query_one(TabbedContent).active}, display={pane.display}")
                    await app.workers.wait_for_complete()

                app.query_one("#policy-gpu", Input).value = "0"
                app.query_one("#mode", Select).value = "auto"
                await click_button("#apply-policy")
                self.assertEqual(state["device_policy"]["mode"], "auto")
                self.assertEqual(state["device_policy"]["idle_seconds"], 321.0)
                app.query_one("#bench-gpu", Input).value = "0"
                await click_button("#start")
                self.assertEqual(state["device_policy"]["mode"], "manual")
                self.assertEqual(len(client.starts), 1)
                self.assertEqual(client.starts[0]["gpu"], "0")
                app.query_one("#stop-id", Input).value = "mock-task"
                start = app.query_one("#start", Button)
                stop = app.query_one("#stop", Button)
                self.assertEqual(start.region.y, stop.region.y)
                self.assertLess(stop.region.right, app.size.width)
                await click_button("#stop")
                self.assertEqual(client.stops, ["mock-task"])

        asyncio.run(check())

    def test_target_based_budget_accounts_for_external_usage(self):
        manager = self.manager()
        manager.policy.max_budget_mib = 81920
        gpu = {**observation()[0], "memory_total_mib": 100000, "memory_used_mib": 40000}
        self.assertEqual(manager.memory_budget(gpu, DevicePolicy(target_memory_pct=80.0)), 40000)
        gpu["memory_used_mib"] = 79000
        self.assertEqual(manager.memory_budget(gpu, DevicePolicy(target_memory_pct=80.0)), 1000)
        gpu["memory_used_mib"] = 81000
        self.assertEqual(manager.memory_budget(gpu, DevicePolicy(target_memory_pct=80.0)), 0)
        gpu["memory_used_mib"] = 0
        manager.policy.max_budget_mib = 4096
        self.assertEqual(manager.memory_budget(gpu, DevicePolicy()), 4096)

    def test_default_request_resolves_automatic_budget_before_launch(self):
        manager = self.manager()
        manager.open()
        self.addCleanup(manager.close)
        task = manager.start(Benchmark(gpu="0", kind="training"))
        self.assertEqual(task["request"]["budget_mib"], manager.policy.max_budget_mib)

    def test_duration_only_request_has_no_step_limit(self):
        manager = self.manager()
        manager.open()
        self.addCleanup(manager.close)
        task = manager.start(Benchmark(gpu="0", kind="compute", seconds=5))
        self.assertIsNone(task["request"]["steps"])
        self.assertEqual(task["request"]["seconds"], 5)
        self.assertEqual(Benchmark(gpu="0", kind="compute", steps=2).steps, 2)


    def test_duration_worker_loop_and_graceful_deadline(self):
        import itertools
        from worker import iterations
        self.assertEqual(list(iterations(2)), [0, 1])
        self.assertEqual(list(itertools.islice(iterations(0), 4)), [0, 1, 2, 3])
        code = """
import signal
import time
from worker import finish_at_deadline, DeadlineReached
signal.signal(signal.SIGALRM, finish_at_deadline)
signal.setitimer(signal.ITIMER_REAL, 0.05)
try:
    time.sleep(10)
except DeadlineReached:
    print("duration completed")
"""
        result = subprocess.run([sys.executable, "-c", code], text=True,
                                capture_output=True, timeout=5, check=True)
        self.assertIn("duration completed", result.stdout)

    def test_300_second_manual_request_and_precise_limit_error(self):
        manager = self.manager()
        manager.policy.max_seconds = 3600
        manager.open()
        self.addCleanup(manager.close)
        task = manager.start(Benchmark(gpu="0", kind="compute", seconds=300, budget_mib=256))
        self.assertEqual(task["request"]["seconds"], 300)
        self.assertIsNone(task["request"]["steps"])
        manager.stop(task["id"])
        with self.assertRaisesRegex(ControlError, "requested duration 3601s exceeds policy limit 3600s"):
            manager.start(Benchmark(gpu="0", kind="compute", seconds=3601))

    def test_monitor_mode_stops_and_blocks_restart(self):
        m = self.manager()
        m.open()
        self.addCleanup(m.close)
        task = self.start(m)
        m.set_device_policy("0", DevicePolicy(mode="monitor"))
        self.assertIsNotNone(self.processes[-1].poll())
        with self.assertRaises(ControlError):
            self.start(m)
        m.schedule()
        self.assertFalse(m.active)
        self.assertEqual(m.tasks()[0]["id"], task["id"])

    def test_temperature_and_missing_gpu_stop_workers(self):
        m = self.manager()
        m.open()
        self.addCleanup(m.close)
        for state in ([{**observation()[0], "temperature_c": 95}], []):
            self.gpus = observation()
            self.start(m)
            self.gpus = state
            with m.guard:
                m.tick()
            self.assertIsNotNone(self.processes[-1].poll())

    def test_monitor_recovery_updates_health(self):
        m = self.manager()
        m.open()
        self.addCleanup(m.close)
        m.monitor = lambda: (_ for _ in ()).throw(FileNotFoundError("test-monitor"))
        with m.guard:
            m.tick()
        with self.assertRaises(ControlError):
            m.health()
        m.monitor = observation
        with m.guard:
            m.tick()
        self.assertEqual(m.health()["status"], "ok")
        self.assertIn("GPU monitoring recovered", [e["message"] for e in m.event_log()])

    def test_failed_spawn_has_no_active_task(self):
        def fail(*args, **kwargs):
            raise OSError("test spawn failure")
        m = self.manager(launch=fail)
        m.open()
        self.addCleanup(m.close)
        with self.assertRaisesRegex(ControlError, "test spawn failure"):
            self.start(m)
        self.assertFalse(m.active)

    def test_single_instance_exclusion(self):
        m = self.manager()
        m.open()
        self.addCleanup(m.close)
        second = self.manager()
        with self.assertRaises(BlockingIOError):
            second.open()

    def test_concurrent_start_allows_only_one_worker(self):
        from concurrent.futures import ThreadPoolExecutor
        m = self.manager()
        m.open()
        self.addCleanup(m.close)
        def start():
            try:
                return self.start(m)["id"]
            except ControlError:
                return None
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: start(), range(4)))
        self.assertEqual(sum(result is not None for result in results), 1)
        self.assertEqual(len(self.processes), 1)

    def test_shared_unknown_process_memory_fails_closed(self):
        m = self.manager()
        m.policy.shared_gpu = True
        self.gpus[0]["processes"] = [{"pid": 42, "name": "external", "memory_used_mib": None}]
        self.gpus[0]["pids"] = [42]
        m.open()
        self.addCleanup(m.close)
        with self.assertRaisesRegex(ControlError, "memory unavailable"):
            self.start(m)
        self.assertFalse(self.processes)

    def test_api_invalid_inputs_and_lock_owner_conflict(self):
        with TestClient(create_app(self.manager(), token=TOKEN)) as c:
            self.assertEqual(c.get("/api/v1/tasks", headers={"Authorization": "Bearer wrong"}).status_code, 401)
            for payload in ({"gpu": "0", "kind": "invalid"}, {"gpu": "0", "kind": "training", "seconds": -1},
                            {"gpu": "0", "kind": "training", "budget_mib": 12}):
                self.assertEqual(c.post("/api/v1/tasks/start", headers=AUTH, json=payload).status_code, 422)
            self.assertEqual(c.post("/api/v1/gpus/0/release", headers=AUTH, json={"owner": "one"}).status_code, 200)
            self.assertEqual(c.post("/api/v1/gpus/0/unlock", headers=AUTH, json={"owner": "two"}).status_code, 409)
            self.assertEqual(c.post("/api/v1/gpus/0/unlock", headers=AUTH, json={"owner": "one"}).status_code, 200)

    def test_auto_requires_idle_and_respects_resource_lock(self):
        m = self.manager()
        m.open()
        self.addCleanup(m.close)
        m.set_device_policy("0", DevicePolicy(mode="auto", idle_seconds=1.0, cooldown_seconds=1.0))
        self.gpus = [{**observation()[0], "utilization_pct": 95}]
        with m.guard:
            m.tick()
            m.schedule()
        self.assertFalse(m.active)
        self.gpus = observation()
        with m.guard:
            m.tick()
            m.schedule()
        self.assertFalse(m.active)
        m.idle_since[GPU] = time.monotonic() - 10
        m.release("0", "test-lock")
        m.schedule()
        self.assertFalse(m.active)
        m.unlock("0", "test-lock")
        m.idle_since[GPU] = time.monotonic() - 10
        m.schedule()
        self.assertEqual(len(self.processes), 1)

    def test_manual_mode_does_not_redispatch(self):
        m = self.manager()
        m.open()
        self.addCleanup(m.close)
        m.set_device_policy("0", DevicePolicy(mode="auto", idle_seconds=1.0, cooldown_seconds=1.0))
        m.idle_since[GPU] = time.monotonic() - 10
        m.schedule()
        self.assertEqual(len(self.processes), 1)
        m.set_device_policy("0", DevicePolicy(mode="manual", cooldown_seconds=1.0))
        m.stop(next(iter(m.active.values())).id)
        m.cooldowns.clear()
        m.idle_since[GPU] = time.monotonic() - 10
        m.schedule()
        self.assertEqual(len(self.processes), 1)

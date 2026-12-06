"""Opt-in GPU-0 validation. Run explicitly, never through unittest discovery."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cli import Client
from manager import Benchmark, ControlError, DevicePolicy, Manager, Policy, read_gpus

results = []
def record(name, **details):
    results.append({"name": name, "result": "PASS", **details})
    print(json.dumps(results[-1]), flush=True)

def wait_until(callback, seconds=40):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = callback()
        if result:
            return result
        time.sleep(0.2)
    raise TimeoutError("condition did not become true")

def finish(manager, task_id):
    task = next(t for t in manager.tasks() if t["id"] == task_id)
    return task if task["status"] != "running" else None

client = Client()
owner = "elasticgpu-live-validation"
manager = None
external = None
locked = False
try:
    assert not any(t["status"] == "running" for t in client.call("tasks")), "production has active jobs"
    gpu = client.call("gpus/0")
    assert not gpu["pids"], "GPU 0 has external processes"
    assert client.handoff("release", "0", owner)["verified"]
    locked = True
    key = gpu["uuid"]
    with tempfile.TemporaryDirectory(prefix="elasticgpu-validation-") as directory:
        directory = Path(directory)
        policy = Policy(
            worker_python=client.call("policies")["worker_python"],
            devices={key: DevicePolicy(mode="manual", target_memory_pct=3.0, idle_seconds=1.0,
                                       cooldown_seconds=1.0, batch_size=2)},
            shared_gpu=True, max_seconds=30, max_steps=2, max_budget_mib=4096,
            reserve_mib=1024, monitor_interval_seconds=0.25,
            external_growth_mib=512, utilization_jump_pct=100,
        )
        manager = Manager(policy, directory / "state", directory / "logs")
        manager.open()
        try:
            manager.set_device_policy("0", DevicePolicy(mode="monitor", cooldown_seconds=1.0))
            count = len(manager.tasks())
            time.sleep(1)
            assert len(manager.tasks()) == count
            try:
                manager.start(Benchmark(gpu="0", kind="compute"))
            except ControlError:
                record("monitor blocks work and keeps sampling", last_sample=manager.health()["last_sample_at"])
            else:
                raise AssertionError("monitor mode started a job")
            manager.set_device_policy("0", DevicePolicy(mode="manual", cooldown_seconds=1.0))
            for kind, budget in (("memory", 1024), ("compute", 1024), ("training", 2048)):
                time.sleep(1.1)
                task = manager.start(Benchmark(gpu="0", kind=kind, seconds=30, steps=2,
                                               budget_mib=budget, allocation_mib=128, batch_size=2))
                done = wait_until(lambda: finish(manager, task["id"]))
                log = (directory / "logs" / (task["id"] + ".log")).read_text()
                assert done["status"] == "completed", (done, log)
                assert manager.release("0", owner)["verified"]
                manager.unlock("0", owner)
                record("manual " + kind, task=task["id"], worker_log=log.strip())
            time.sleep(1.1)
            start = time.monotonic()
            task = manager.start(Benchmark(gpu="0", kind="compute", seconds=10, budget_mib=1024))
            done = wait_until(lambda: finish(manager, task["id"]), 20)
            elapsed = time.monotonic() - start
            assert 9 <= elapsed <= 16, (done, elapsed)
            record("duration-only deadline", elapsed_seconds=round(elapsed, 3), status=done["status"])
            time.sleep(1.1)

            code = """
import sys, torch
a = torch.empty(128 * 1024**2, dtype=torch.uint8, device='cuda')
a.fill_(1)
torch.cuda.synchronize()
print('ready', flush=True)
sys.stdin.readline()
b = torch.empty(1024 * 1024**2, dtype=torch.uint8, device='cuda')
b.fill_(1)
torch.cuda.synchronize()
print('grown', flush=True)
sys.stdin.readline()
"""
            external = subprocess.Popen(
                [policy.worker_python, "-u", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONDONTWRITEBYTECODE": "1"},
            )
            assert select.select([external.stdout], [], [], 30)[0]
            assert external.stdout.readline().strip() == "ready"
            wait_until(lambda: any(external.pid in g["pids"] for g in read_gpus()))
            # Establish a baseline containing the external job.
            time.sleep(1)
            task = manager.start(Benchmark(gpu="0", kind="training", seconds=30,
                                           budget_mib=2048, batch_size=2))
            time.sleep(5)
            assert finish(manager, task["id"]) is None, manager.tasks()
            record("shared GPU coexistence", external_pid=external.pid, owned_pid=task["pid"])
            before = time.monotonic()
            external.stdin.write("grow\n")
            external.stdin.flush()
            assert select.select([external.stdout], [], [], 20)[0]
            assert external.stdout.readline().strip() == "grown"
            done = wait_until(lambda: finish(manager, task["id"]), 10)
            latency = time.monotonic() - before
            assert done["reason"] == "external GPU memory grew rapidly", done
            assert external.poll() is None
            assert manager.release("0", owner)["verified"]
            manager.unlock("0", owner)
            record("external memory growth yields owned worker", latency_seconds=round(latency, 3),
                   external_survived=True)
            external.terminate()
            external.wait(timeout=10)
            external = None
            wait_until(lambda: not next(g for g in read_gpus() if g["uuid"] == key)["pids"])

            previous_ids = {t["id"] for t in manager.tasks()}
            manager.set_device_policy("0", DevicePolicy(mode="auto", target_memory_pct=3.0,
                                                        idle_seconds=1.0, cooldown_seconds=1.0,
                                                        batch_size=2))
            first = wait_until(lambda: next((t for t in manager.tasks() if t["id"] not in previous_ids), None))
            wait_until(lambda: finish(manager, first["id"]))
            second = wait_until(lambda: next((t for t in manager.tasks()
                                              if t["id"] not in previous_ids | {first["id"]}), None))
            record("automatic dispatch and redispatch", first=first["id"], second=second["id"])
            manager.set_device_policy("0", DevicePolicy(mode="monitor", cooldown_seconds=1.0))
            assert finish(manager, second["id"]) is not None
            count = len(manager.tasks())
            time.sleep(2)
            assert len(manager.tasks()) == count
            record("auto to monitor stops and inhibits restart")
            assert manager.release("0", owner)["verified"]
            manager.close()
            manager = None
            restored = Manager(policy, directory / "state", directory / "logs")
            restored.open()
            manager = restored
            assert restored.policy.devices[key].mode == "monitor"
            assert restored.inventory("0")["locked"]
            restored.unlock("0", owner)
            record("mode and resource lock survive restart")
        finally:
            if manager:
                manager.close()
                manager = None
finally:
    if manager:
        manager.close()
    if external and external.poll() is None:
        external.terminate()
        external.wait(timeout=10)
    if locked:
        client.handoff("unlock", "0", owner)
    Path("tests/live-results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Production lock released; results saved.", flush=True)

"""Local GPU observation, benchmark ownership, and scheduler handoff."""
import csv
import fcntl
import json
import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)
RELEASE_VERIFY_SECONDS = 4


class DevicePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["monitor", "manual", "auto"] = "monitor"
    target_memory_pct: float = Field(default=80, ge=1, le=90)
    target_utilization_pct: int = Field(default=80, ge=1, le=100)
    idle_seconds: float = Field(default=30, ge=1, le=3600)
    cooldown_seconds: float = Field(default=60, ge=1, le=3600)
    model: Literal["resnet18", "resnet50", "mobilenet_v3_small"] = "resnet18"
    batch_size: int = Field(default=32, ge=1, le=512)


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    allowed_gpu_uuids: list[str] = Field(default_factory=list)
    worker_python: str = sys.executable
    devices: dict[str, DevicePolicy] = Field(default_factory=dict)
    shared_gpu: bool = False
    memory_limit_pct: float = Field(default=90, ge=10, le=99)
    external_growth_mib: int = Field(default=1024, ge=1)
    utilization_jump_pct: int = Field(default=30, ge=1, le=100)
    max_seconds: int = Field(default=60, ge=1, le=86400)
    max_steps: int = Field(default=100, ge=1, le=1000)
    max_budget_mib: int = Field(default=1024, ge=256, le=131072)
    reserve_mib: int = Field(default=1024, ge=256)
    max_temperature_c: int = Field(default=80, ge=30, le=95)
    monitor_interval_seconds: float = Field(default=2, ge=0.25, le=10)

    @model_validator(mode="after")
    def validate_uuids(self):
        for value in self.allowed_gpu_uuids:
            if not value.startswith("GPU-") or value != "GPU-" + str(uuid.UUID(value[4:])):
                raise ValueError("allowed_gpu_uuids must contain full GPU UUIDs")
        return self


class Benchmark(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    gpu: str = Field(min_length=1, max_length=80)
    kind: Literal["memory", "compute", "training"]
    seconds: int = Field(default=30, ge=1, le=86400)
    steps: int | None = Field(default=None, ge=1, le=1000)
    budget_mib: int = Field(default=0, ge=0, le=131072)
    allocation_mib: int = Field(default=64, ge=1, le=131072)
    model: Literal["resnet18", "resnet50", "mobilenet_v3_small"] = "resnet18"
    batch_size: int = Field(default=32, ge=1, le=512)

    @model_validator(mode="after")
    def check_budget(self):
        if 0 < self.budget_mib < 256:
            raise ValueError("budget_mib must be 0 (automatic) or at least 256")
        if self.kind == "memory" and self.budget_mib and self.allocation_mib > self.budget_mib:
            raise ValueError("allocation_mib exceeds budget_mib")
        return self


class ControlError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def smi_rows(query):
    output = subprocess.run(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=3,
    ).stdout
    return csv.reader(output.splitlines(), skipinitialspace=True)


def metric(value):
    value = value.strip()
    if value in {"[N/A]", "N/A", "[Not Supported]", "[Not Available]"}:
        return None
    return int(value)


def read_gpus():
    gpus = {}
    for row in smi_rows(
        "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,"
        "temperature.gpu,mig.mode.current"
    ):
        index, key, name, utilization, used, total, temperature, mig = row
        gpus[key] = {
            "uuid": key, "index": int(index), "name": name,
            "utilization_pct": metric(utilization), "memory_used_mib": metric(used),
            "memory_total_mib": metric(total), "temperature_c": metric(temperature),
            "mig_enabled": mig.strip() == "Enabled", "pids": [], "processes": [],
        }
    for key, pid, name, used in smi_rows("--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory"):
        if key not in gpus:
            raise ValueError(f"process query returned an unknown GPU: {key}")
        gpus[key]["pids"].append(int(pid))
        gpus[key]["processes"].append({
            "pid": int(pid), "name": name, "memory_used_mib": metric(used),
        })
    return list(gpus.values())


@dataclass
class Task:
    id: str
    gpu_uuid: str
    request: Benchmark
    process: subprocess.Popen
    started_at: float
    deadline: float
    status: str = "running"
    reason: str | None = None

    def snapshot(self):
        return {
            "id": self.id, "gpu_uuid": self.gpu_uuid, "pid": self.process.pid,
            "started_at": self.started_at, "status": self.status,
            "reason": self.reason, "exit_code": self.process.returncode,
            "request": self.request.model_dump(),
        }


class Manager:
    def __init__(self, policy, state_dir, log_dir, monitor=read_gpus, launch=subprocess.Popen):
        self.policy = policy
        self.state_dir = Path(state_dir)
        self.log_dir = Path(log_dir)
        self.monitor = monitor
        self.launch = launch
        self.guard = threading.RLock()
        self.shutdown = threading.Event()
        self.events = deque(maxlen=200)
        self.finished = deque(maxlen=200)
        self.active = {}
        self.pending_release = {}
        self.locks = {}
        self.thread = None
        self.cooldowns = {}
        self.idle_since = {}
        self.instance = None
        self.history = deque(maxlen=600)
        self.latest_gpus = []
        self.last_sample_at = None
        self.monitor_error = None

    def open(self):
        self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        instance = (self.state_dir / "manager.lock").open("a")
        try:
            fcntl.flock(instance, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = self.state_dir / "locks.json"
            if path.exists():
                locks = json.loads(path.read_text())
                if not isinstance(locks, dict) or not all(isinstance(v, str) for v in locks.values()):
                    raise ValueError("invalid persisted GPU locks")
                self.locks = locks
        except BaseException:
            instance.close()
            raise
        self.instance = instance
        self.tick()
        policy_path = self.state_dir / "policies.json"
        if policy_path.exists():
            self.policy = Policy.model_validate_json(policy_path.read_text())
        self.thread = threading.Thread(target=self.watch, name="gpu-monitor", daemon=True)
        self.thread.start()

    def close(self):
        self.shutdown.set()
        if self.thread is not None:
            self.thread.join()
        with self.guard:
            try:
                self.stop_batch(list(self.active.values()), "service shutdown")
            finally:
                if self.instance is not None:
                    self.instance.close()

    def event(self, message):
        LOG.info("%s", message)
        self.events.append({"time": time.time(), "message": message})

    def event_log(self):
        with self.guard:
            return list(self.events)

    def save_locks(self, locks):
        path = self.state_dir / "locks.json"
        temp = path.with_suffix(".tmp")
        with temp.open("w") as stream:
            json.dump(locks, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
        self.locks = locks

    def observe(self):
        try:
            return self.monitor()
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise ControlError(503, f"GPU monitoring unavailable: {exc}") from exc

    @staticmethod
    def find(gpus, gpu):
        for observed in gpus:
            if gpu in {observed["uuid"], str(observed["index"])}:
                return observed
        raise ControlError(404, f"GPU {gpu} was not found")

    def owned_pids(self, key):
        task = self.active.get(key)
        return {task.process.pid} if task and task.process.poll() is None else set()

    def describe(self, gpu):
        key = gpu["uuid"]
        owned = self.owned_pids(key)
        return {
            **gpu, "device_policy": self.policy.devices.get(key, DevicePolicy()).model_dump(),
            "suggested_budget_mib": self.memory_budget(gpu, self.policy.devices.get(key, DevicePolicy())) if gpu["memory_used_mib"] is not None and gpu["memory_total_mib"] is not None else None,
            "cooldown_remaining": max(0, self.cooldowns.get(key, 0) - time.monotonic()),
            "locked": key in self.locks or "*" in self.locks,
            "lock_owner": self.locks.get(key), "all_lock_owner": self.locks.get("*"),
            "owned_pids": sorted(owned),
            "external_pids": sorted(set(gpu["pids"]) - owned),
        }

    def check_monitor(self):
        if self.monitor_error is not None:
            raise ControlError(503, self.monitor_error)

    def health(self):
        with self.guard:
            self.check_monitor()
            return {"status": "ok", "gpus": len(self.latest_gpus),
                    "last_sample_at": self.last_sample_at}

    def inventory(self, gpu=None):
        with self.guard:
            self.check_monitor()
            if gpu is not None:
                return self.describe(self.find(self.latest_gpus, gpu))
            return [self.describe(entry) for entry in self.latest_gpus]

    def tasks(self):
        with self.guard:
            self.reap()
            return [task.snapshot() for task in self.active.values()] + list(self.finished)

    def memory_budget(self, gpu, device):
        used, total = gpu["memory_used_mib"], gpu["memory_total_mib"]
        if used is None or total is None:
            raise ControlError(503, "GPU memory measurements are unavailable")
        return max(0, min(
            int(total * device.target_memory_pct / 100) - used,
            total - used - self.policy.reserve_mib,
            int(total * self.policy.memory_limit_pct / 100) - used - self.policy.reserve_mib,
            self.policy.max_budget_mib,
        ))

    def start(self, request):
        with self.guard:
            self.reap()
            if self.shutdown.is_set():
                raise ControlError(503, "service is shutting down")
            if not self.policy.allowed_gpu_uuids and not self.policy.devices:
                raise ControlError(403, "GPU benchmarks are disabled in config.json")
            gpu = self.find(self.observe(), request.gpu)
            key = gpu["uuid"]
            device = self.policy.devices.get(key)
            if key not in self.policy.allowed_gpu_uuids and (device is None or device.mode == "monitor"):
                raise ControlError(403, "GPU is outside the configured benchmark allowlist")
            if request.seconds > self.policy.max_seconds:
                raise ControlError(422, f"requested duration {request.seconds}s exceeds policy limit {self.policy.max_seconds}s")
            if request.steps is not None and request.steps > self.policy.max_steps:
                raise ControlError(422, f"requested steps {request.steps} exceeds policy limit {self.policy.max_steps}")
            if not (ROOT / "worker.py").is_file():
                raise ControlError(503, "worker entry point unavailable")
            if device is not None and device.mode == "monitor":
                raise ControlError(409, "GPU is in monitor mode")
            if time.monotonic() < self.cooldowns.get(key, 0):
                raise ControlError(409, "GPU is cooling down")
            if request.budget_mib == 0:
                budget = self.memory_budget(gpu, device or DevicePolicy())
                if budget < 256:
                    raise ControlError(409, "insufficient headroom below the GPU memory target")
                if request.kind == "memory" and request.allocation_mib > budget:
                    raise ControlError(422, "memory allocation exceeds the calculated budget")
                request = request.model_copy(update={"budget_mib": budget})
            if request.budget_mib > self.policy.max_budget_mib:
                raise ControlError(422, "GPU memory budget exceeds policy")
            if key in self.active or key in self.locks or "*" in self.locks:
                raise ControlError(409, "GPU is busy or locked")
            if (gpu["pids"] and not self.policy.shared_gpu) or gpu["mig_enabled"] or self.hot(gpu):
                raise ControlError(409, "GPU has an external process, uses MIG, or has an unsafe temperature")
            if self.policy.shared_gpu:
                processes = gpu.get("processes")
                if processes is None or any(p["memory_used_mib"] is None for p in processes):
                    raise ControlError(503, "external process memory unavailable")
            used, total = gpu["memory_used_mib"], gpu["memory_total_mib"]
            if used is None or total is None or total - used < request.budget_mib + self.policy.reserve_mib:
                raise ControlError(409, "GPU has insufficient observed free memory")
            self.pending_release.pop(key, None)
            task_id = uuid.uuid4().hex
            command = [
                self.policy.worker_python, "-u", str(ROOT / "worker.py"), request.kind,
                "--parent", str(os.getpid()), "--seconds", str(request.seconds),
                "--steps", str(request.steps or 0), "--budget-mib", str(request.budget_mib),
                "--allocation-mib", str(request.allocation_mib),
                "--batch-size", str(request.batch_size), "--model", request.model,
            ]
            if device is not None and request.kind == "training":
                command.append("--fill-budget")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu["index"]), "ELASTICGPU_GPU_UUID": key, "PYTHONDONTWRITEBYTECODE": "1"}
            started = time.monotonic()
            try:
                with (self.log_dir / f"{task_id}.log").open("x") as log:
                    process = self.launch(command, env=env, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                          pass_fds=(self.instance.fileno(),))
            except OSError as exc:
                raise ControlError(503, f"could not start benchmark: {exc}") from exc
            task = Task(task_id, key, request, process, time.time(), started + request.seconds)
            self.active[key] = task
            self.event(f"Started {task_id} on {key} (PID {process.pid})")
            return task.snapshot()

    def hot(self, gpu):
        temp = gpu["temperature_c"]
        return temp is None or temp >= self.policy.max_temperature_c

    def finish(self, task, status, reason):
        self.active.pop(task.gpu_uuid)
        device = self.policy.devices.get(task.gpu_uuid, DevicePolicy())
        if task.gpu_uuid in self.policy.devices:
            self.cooldowns[task.gpu_uuid] = time.monotonic() + device.cooldown_seconds
        self.idle_since.pop(task.gpu_uuid, None)
        self.pending_release.setdefault(task.gpu_uuid, set()).add(task.process.pid)
        task.status = status
        task.reason = reason
        snapshot = task.snapshot()
        self.finished.appendleft(snapshot)
        self.event(f"{task.id} {status}: {reason}")
        return snapshot

    def reap(self):
        for task in list(self.active.values()):
            code = task.process.poll()
            if code is not None:
                status = "completed" if code == 0 else "failed"
                self.finish(task, status, f"worker exit code {code}")

    def stop_batch(self, tasks, reason):
        if not tasks:
            return []
        for task in tasks:
            task.process.terminate()
        deadline = time.monotonic() + 2
        for task in tasks:
            try:
                task.process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                task.process.kill()
        deadline = time.monotonic() + 2
        stopped = []
        for task in tasks:
            try:
                task.process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                continue
            stopped.append(self.finish(task, "stopped", reason))
        if len(stopped) != len(tasks):
            raise ControlError(503, "a worker did not exit after SIGKILL; retry release before using the GPU")
        return stopped

    def stop(self, task_id):
        with self.guard:
            self.reap()
            for task in self.active.values():
                if task.id == task_id:
                    return self.stop_batch([task], "requested stop")[0]
            for task in self.finished:
                if task["id"] == task_id:
                    return task
            raise ControlError(404, "task was not found")

    def lock_key(self, gpu):
        if gpu is None:
            return "*"
        # A persisted UUID can be used to retry a handoff while monitoring recovers.
        if gpu in self.active or gpu in self.locks or gpu in self.policy.allowed_gpu_uuids:
            return gpu
        return self.find(self.observe(), gpu)["uuid"]

    def release(self, gpu, owner):
        with self.guard:
            key = self.lock_key(gpu)
            if key in self.locks and self.locks[key] != owner:
                raise ControlError(409, "GPU lock belongs to another owner")
            self.save_locks({**self.locks, key: owner})
            self.reap()
            workers = [task for uid, task in self.active.items() if key in {"*", uid}]
            stopped = self.stop_batch(workers, "released")
            # The scheduler must receive a failed response if driver state cannot be verified.
            keys = set(self.pending_release) if key == "*" else {key}
            self.verify_release(keys)
            self.event(f"Released {key} to {owner}")
            return {"gpu": key, "owner": owner, "stopped": stopped, "verified": True}

    def verify_release(self, keys):
        deadline = time.monotonic() + RELEASE_VERIFY_SECONDS
        while True:
            gpus = {gpu["uuid"]: set(gpu["pids"]) for gpu in self.observe()}
            for key in keys & gpus.keys():
                if not (self.pending_release.get(key, set()) & gpus[key]):
                    self.pending_release.pop(key, None)
            if keys <= gpus.keys() and not (keys & self.pending_release.keys()):
                return
            if time.monotonic() >= deadline:
                raise ControlError(503, "could not verify driver release; lock remains held")
            time.sleep(0.25)

    def unlock(self, gpu, owner):
        with self.guard:
            key = self.lock_key(gpu)
            if key in self.locks and self.locks[key] != owner:
                raise ControlError(409, "GPU lock belongs to another owner")
            if key in self.locks:
                locks = dict(self.locks)
                del locks[key]
                self.save_locks(locks)
                self.event(f"Unlocked {key} for {owner}")
            return {"gpu": key, "locked": bool(key in self.locks or "*" in self.locks)}

    def tick(self):
        self.reap()
        try:
            snapshot = self.observe()
        except ControlError as exc:
            if self.monitor_error is None:
                self.event(str(exc))
            self.idle_since.clear()
            self.monitor_error = str(exc)
            self.stop_batch(list(self.active.values()), "monitoring failed")
            return
        if self.monitor_error is not None:
            self.event("GPU monitoring recovered")
        self.monitor_error = None
        previous = {gpu["uuid"]: gpu for gpu in self.latest_gpus}
        self.latest_gpus = snapshot
        self.last_sample_at = time.time()
        self.history.append({"time": self.last_sample_at, "gpus": snapshot})
        gpus = {gpu["uuid"]: gpu for gpu in snapshot}
        for key, pids in list(self.pending_release.items()):
            if key in gpus and not pids.intersection(gpus[key]["pids"]):
                del self.pending_release[key]
        stop_reasons = {}
        for key, task in self.active.items():
            gpu = gpus.get(key)
            if time.monotonic() >= task.deadline:
                stop_reasons[key] = "time limit"
            elif gpu is None or self.hot(gpu):
                stop_reasons[key] = "GPU missing or temperature guard"
            elif not self.policy.shared_gpu and set(gpu["pids"]) - {task.process.pid}:
                stop_reasons[key] = "external GPU process detected"
            elif self.policy.shared_gpu:
                reason = self.pressure_reason(gpu, previous.get(key), task.process.pid)
                if reason:
                    stop_reasons[key] = reason
        for reason in set(stop_reasons.values()):
            workers = [self.active[key] for key, why in stop_reasons.items() if why == reason]
            self.stop_batch(workers, reason)

    def set_device_policy(self, gpu, request):
        with self.guard:
            key = self.find(self.observe(), gpu)["uuid"]
            candidate = self.policy.model_copy(deep=True)
            candidate.devices[key] = request
            path = self.state_dir / "policies.json"
            temp = path.with_suffix(".tmp")
            with temp.open("w") as stream:
                stream.write(candidate.model_dump_json(indent=2))
                stream.flush()
                os.fsync(stream.fileno())
            temp.replace(path)
            self.policy = candidate
            self.idle_since.pop(key, None)
            if request.mode == "monitor" and key in self.active:
                self.stop_batch([self.active[key]], "switched to monitor mode")
            self.event(f"Policy changed on {key}: {request.mode}")
            return request.model_dump()

    def schedule(self):
        now = time.monotonic()
        for gpu in self.latest_gpus:
            key = gpu["uuid"]
            device = self.policy.devices.get(key)
            if device is None or device.mode != "auto" or key in self.active:
                continue
            if key in self.locks or "*" in self.locks or now < self.cooldowns.get(key, 0):
                self.idle_since.pop(key, None)
                continue
            utilization = gpu["utilization_pct"]
            if utilization is None or utilization >= device.target_utilization_pct:
                self.idle_since.pop(key, None)
                continue
            since = self.idle_since.setdefault(key, now)
            if now - since < device.idle_seconds:
                continue
            total, used = gpu["memory_total_mib"], gpu["memory_used_mib"]
            if total is None or used is None:
                continue
            budget = self.memory_budget(gpu, device)
            if budget < 256:
                continue
            try:
                self.start(Benchmark(gpu=key, kind="training", seconds=self.policy.max_seconds,
                                     steps=self.policy.max_steps, budget_mib=budget,
                                     batch_size=device.batch_size, model=device.model))
            except ControlError as exc:
                self.cooldowns[key] = now + device.cooldown_seconds
                self.event(f"Automatic start deferred on {key}: {exc}")

    def pressure_reason(self, gpu, previous, owned_pid):
        used, total = gpu["memory_used_mib"], gpu["memory_total_mib"]
        if used is None or total is None:
            return "memory monitoring unavailable"
        if total - used < self.policy.reserve_mib or used / total * 100 >= self.policy.memory_limit_pct:
            return "GPU memory protection threshold"
        external = [p for p in gpu.get("processes", []) if p["pid"] != owned_pid]
        if any(p["memory_used_mib"] is None for p in external):
            return "external memory monitoring unavailable"
        if previous is None:
            return None
        before = sum(p["memory_used_mib"] or 0 for p in previous.get("processes", [])
                     if p["pid"] != owned_pid)
        current = sum(p["memory_used_mib"] for p in external)
        if current - before >= self.policy.external_growth_mib:
            return "external GPU memory grew rapidly"
        utilization, old_utilization = gpu["utilization_pct"], previous["utilization_pct"]
        if external and utilization is not None and old_utilization is not None:
            if utilization - old_utilization >= self.policy.utilization_jump_pct:
                return "GPU utilization rose rapidly with external processes"
        return None

    def watch(self):
        while not self.shutdown.wait(self.policy.monitor_interval_seconds):
            with self.guard:
                try:
                    self.tick()
                    if self.monitor_error is None:
                        self.schedule()
                except ControlError as exc:
                    self.event(str(exc))

"""Textual terminal client for ElasticGPU."""
import argparse
import asyncio
from datetime import datetime
from urllib.parse import quote

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, Select, Static, TabbedContent, TabPane

from cli import APIError, BENCHMARKS, Client


class ElasticGPU(App):
    TITLE = "ElasticGPU"
    BINDINGS = [("r", "refresh_now", "Refresh"), ("ctrl+q", "quit", "Quit")]
    CSS = """
    #connection { height: 1; padding: 0 1; }
    #benchmark { height: auto; border: round $accent; padding: 0 1; }
    #task-actions { height: 3; }
    #task-actions Input { width: 1fr; min-width: 0; }
    #benchmark-actions Button { width: auto; margin-right: 1; }
    #benchmark Horizontal { height: 3; }
    #benchmark Input, #benchmark Select { width: 1fr; }
    #gpus { height: 1fr; }
    #handoff { height: auto; }
    #handoff Horizontal { height: 3; }
    #handoff Input { width: 1fr; }
    #tasks-table { height: 12; }
    #policy-targets { height: 3; }
    """

    def __init__(self, client, interval=2):
        super().__init__()
        self.client = client
        self.interval = interval
        self.refreshing = False
        self.mutating = False
        self.duration_limit = None

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("Connecting…", id="connection", markup=False)
        with TabbedContent():
            with TabPane("GPUs"):
                yield DataTable(id="gpus")
                with Vertical(id="handoff"):
                    yield Label("Enter a GPU index or UUID to release it and lock out benchmarks")
                    with Horizontal():
                        yield Input(placeholder="GPU index or UUID", id="lock-gpu")
                        yield Input("operator", placeholder="Lock owner", id="owner")
                    with Horizontal():
                        yield Button("Release GPU", id="release", variant="warning")
                        yield Button("Unlock GPU", id="unlock")
            with TabPane("Benchmarks"):
                with VerticalScroll():
                    with Vertical(id="benchmark"):
                        yield Label("GPU index or UUID and benchmark type")
                        with Horizontal():
                            yield Input("0", placeholder="GPU index or UUID", id="bench-gpu")
                            yield Select([(kind, kind) for kind in BENCHMARKS], value="training",
                                         allow_blank=False, id="kind")
                        yield Label("Duration seconds | GPU budget MiB (0 = target-based) | allocation MiB (memory test only)")
                        with Horizontal():
                            yield Input("300", type="integer", id="seconds")
                            yield Input("0", type="integer", id="budget")
                            yield Input("64", type="integer", id="allocation")
                        yield Static("Loading duration policy…", id="duration-policy", markup=False)
                        yield Static("Select a GPU to preview its memory budget.", id="memory-preview", markup=False)
                        yield Label("Training model and batch size")
                        with Horizontal():
                            yield Select([(m, m) for m in ("resnet18", "resnet50", "mobilenet_v3_small")],
                                         value="resnet18", allow_blank=False, id="bench-model")
                            yield Input("16", type="integer", id="bench-batch")
                        with Horizontal(id="benchmark-actions"):
                            yield Button("Start once (manual mode)", id="start", variant="primary")
                            yield Button("Stop selected task", id="stop", variant="warning")
                    with Horizontal(id="task-actions"):
                        yield Input(placeholder="Selected task ID (Enter on a task row)", id="stop-id")
                    yield DataTable(id="tasks-table", cursor_type="row")
            with TabPane("Processes"):
                yield DataTable(id="processes")
            with TabPane("Policies"):
                with VerticalScroll():
                    yield Label("Choose a GPU and mode, then apply. Auto starts after the idle window.")
                    yield Input(placeholder="GPU index or UUID", id="policy-gpu")
                    yield Select([(m, m) for m in ("monitor", "manual", "auto")],
                                 value="monitor", allow_blank=False, id="mode")
                    yield Label("Memory target %, utilization target %, batch size")
                    with Horizontal(id="policy-targets"):
                        yield Input("80", id="target-memory", type="number")
                        yield Input("80", id="target-utilization", type="integer")
                        yield Input("32", id="batch-size", type="integer")
                    yield Select([(m, m) for m in ("resnet18", "resnet50", "mobilenet_v3_small")],
                                 value="resnet18", allow_blank=False, id="policy-model")
                    yield Button("Apply mode and targets", id="apply-policy", variant="primary")
                    yield Static("Loading…", id="policies", markup=False)
            with TabPane("Events"):
                yield DataTable(id="events")
        yield Footer()

    def on_mount(self):
        columns = {
            "gpus": ("Index", "Model", "Memory MiB", "GPU %", "°C", "Mode", "Lock", "UUID"),
            "tasks-table": ("Task", "GPU UUID", "Type", "PID", "Status", "Result"),
            "processes": ("GPU", "PID", "Owner", "Process", "Memory MiB"),
            "events": ("Time", "Event"),
        }
        for table, names in columns.items():
            self.query_one(f"#{table}", DataTable).add_columns(*names)
        self.set_interval(self.interval, self.action_refresh_now)
        self.action_refresh_now()

    def action_refresh_now(self):
        if not self.refreshing:
            self.refreshing = True
            self.run_worker(self.refresh_data())

    @staticmethod
    def show(value):
        return Text(str(value) if value is not None else "—")

    def fill(self, table_id, rows):
        table = self.query_one(f"#{table_id}", DataTable)
        current = table.cursor_row
        old_keys = [row.key.value for row in table.ordered_rows]
        current_key = old_keys[current] if current < len(old_keys) else None
        table.clear()
        for key, columns in rows:
            table.add_row(*(self.show(value) for value in columns), key=key)
        keys = [row.key.value for row in table.ordered_rows]
        if current_key in keys:
            table.move_cursor(row=keys.index(current_key))
        elif table_id == "tasks-table" and keys:
            table.move_cursor(row=0)

    def on_data_table_row_selected(self, event: DataTable.RowSelected):
        if event.data_table.id == "gpus":
            gpu = event.row_key.value
            self.query_one("#policy-gpu", Input).value = gpu
            self.query_one("#bench-gpu", Input).value = gpu
            self.query_one("#lock-gpu", Input).value = gpu
            self.run_worker(self.load_policy(gpu))
        elif event.data_table.id == "tasks-table":
            self.query_one("#stop-id", Input).value = event.row_key.value

    async def load_policy(self, gpu):
        try:
            state = await asyncio.to_thread(self.client.call, f"gpus/{quote(gpu, safe='')}")
            if self.value("policy-gpu") != gpu:
                return
            policy = state["device_policy"]
            self.query_one("#mode", Select).value = policy["mode"]
            self.query_one("#policy-model", Select).value = policy["model"]
            for field, key in (("target-memory", "target_memory_pct"),
                               ("target-utilization", "target_utilization_pct"),
                               ("batch-size", "batch_size")):
                self.query_one(f"#{field}", Input).value = str(policy[key])
        except APIError as exc:
            self.notify(str(exc), severity="error")

    def apply_policy(self, gpu, changes):
        path = f"gpus/{quote(gpu, safe='')}"
        current = self.client.call(path)["device_policy"]
        return self.client.call(path + "/policy", {**current, **changes})

    def start_once(self, payload):
        self.apply_policy(payload["gpu"], {"mode": "manual"})
        return self.client.call("tasks/start", payload)

    async def refresh_data(self):
        try:
            tasks, events, policy = await asyncio.to_thread(
                lambda: tuple(self.client.call(path) for path in ("tasks", "logs", "policies"))
            )
            self.duration_limit = policy.get("max_seconds")
            self.query_one("#duration-policy", Static).update(
                f"Maximum duration: {self.duration_limit} seconds" if self.duration_limit else "Duration policy unavailable"
            )
            self.fill("tasks-table", [
                (task["id"], (task["id"], task["gpu_uuid"], task["request"]["kind"], task["pid"],
                              task["status"], task["reason"])) for task in tasks
            ])
            self.fill("events", [
                (str(i), (datetime.fromtimestamp(event["time"]).strftime("%H:%M:%S"), event["message"]))
                for i, event in enumerate(reversed(events))
            ])
            self.query_one("#policies", Static).update("\n".join(
                [f"API  {self.client.url}", f"TUI refresh  {self.interval:g}s"]
                + [f"{key}  {value}" for key, value in policy.items()]
            ))
            gpus = await asyncio.to_thread(self.client.call, "gpus")
            selected = next((gpu for gpu in gpus
                             if self.value("bench-gpu") in {str(gpu["index"]), gpu["uuid"]}), None)
            if selected is not None:
                policy = selected.get("device_policy", {})
                budget = selected.get("suggested_budget_mib")
                total, used = selected["memory_total_mib"], selected["memory_used_mib"]
                self.query_one("#memory-preview", Static).update(
                    f"GPU memory {used} / {total} MiB | total-device target "
                    f"{policy.get('target_memory_pct', 80):g}% | additional budget "
                    f"{budget} MiB. CUDA overhead is additional; reserve and policy caps apply."
                )
            self.fill("gpus", [
                (gpu["uuid"], (
                    gpu["index"], gpu["name"],
                    f'{gpu["memory_used_mib"]} / {gpu["memory_total_mib"]}',
                    gpu["utilization_pct"], gpu["temperature_c"],
                    gpu.get("device_policy", {}).get("mode", "monitor"),
                    gpu["lock_owner"] or gpu["all_lock_owner"], gpu["uuid"],
                )) for gpu in gpus
            ])
            self.fill("processes", [
                (f'{gpu["uuid"]}:{pid}', (gpu["index"], pid, owner,
                    next((p["name"] for p in gpu.get("processes", []) if p["pid"] == pid), "—"),
                    next((p["memory_used_mib"] for p in gpu.get("processes", []) if p["pid"] == pid), None)))
                for gpu in gpus
                for field, owner in (("owned_pids", "ElasticGPU"), ("external_pids", "External"))
                for pid in gpu[field]
            ])
            self.query_one("#connection", Static).update(f"Connected to {self.client.url}")
        except APIError as exc:
            self.fill("gpus", [])
            self.fill("processes", [])
            self.query_one("#connection", Static).update(str(exc))
        finally:
            self.refreshing = False

    def value(self, field):
        return self.query_one(f"#{field}", Input).value.strip()

    def on_button_pressed(self, event: Button.Pressed):
        if self.mutating:
            return
        action = event.button.id
        try:
            if action == "apply-policy":
                gpu = self.value("policy-gpu")
                if not gpu:
                    raise ValueError("Enter a GPU")
                callback, args = self.apply_policy, (
                    gpu,
                    {"mode": self.query_one("#mode", Select).value,
                     "model": self.query_one("#policy-model", Select).value,
                     "target_memory_pct": float(self.value("target-memory")),
                     "target_utilization_pct": int(self.value("target-utilization")),
                     "batch_size": int(self.value("batch-size"))},
                )
            elif action == "start":
                payload = {
                    "gpu": self.value("bench-gpu"),
                    "model": self.query_one("#bench-model", Select).value,
                    "batch_size": int(self.value("bench-batch")),
                    "kind": self.query_one("#kind", Select).value,
                    "seconds": int(self.value("seconds")),
                    "budget_mib": int(self.value("budget")), "allocation_mib": int(self.value("allocation")),
                }
                if not payload["gpu"]:
                    raise ValueError("Enter a GPU")
                if payload["seconds"] < 1:
                    raise ValueError("Duration must be at least 1 second")
                if self.duration_limit is not None and payload["seconds"] > self.duration_limit:
                    raise ValueError(f"Requested {payload['seconds']}s; current maximum is {self.duration_limit}s")
                callback, args = self.start_once, (payload,)
            elif action == "stop":
                task_id = self.value("stop-id")
                if not task_id:
                    raise ValueError("Enter a benchmark task ID")
                callback, args = self.client.stop, (task_id,)
            else:
                gpu, owner = self.value("lock-gpu"), self.value("owner")
                if not gpu or not owner:
                    raise ValueError("Enter a GPU and lock owner")
                callback, args = self.client.handoff, (action, gpu, owner)
        except ValueError as exc:
            self.notify(str(exc), severity="error")
            return
        self.mutating = True
        self.run_worker(self.mutate(callback, args, action))

    async def mutate(self, callback, args, action):
        try:
            result = await asyncio.to_thread(callback, *args)
            self.notify(f"{action.capitalize()}: {result.get('id') or result.get('gpu') or result.get('mode')}")
        except APIError as exc:
            self.notify(str(exc), severity="error")
        finally:
            self.mutating = False
            self.action_refresh_now()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url")
    parser.add_argument("--token-file")
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    if not 0.25 <= args.interval <= 60:
        parser.error("--interval must be between 0.25 and 60 seconds")
    try:
        ElasticGPU(Client(args.url, args.token_file), args.interval).run()
    except APIError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

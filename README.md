# ElasticGPU

ElasticGPU is a lightweight resource management tool for Linux NVIDIA GPU servers. A background service continuously monitors GPUs and processes, puts idle resources to work through a PyTorch shadow training workload, and releases its own tasks when memory pressure rises or an external application requests resources.

It suits single GPU servers managed over SSH, and also lets business programs dynamically claim and yield GPU resources through the API in environments without a unified scheduler. The background service, TUI, and CLI run independently: after you exit the terminal interface, the service keeps monitoring and managing tasks.

ElasticGPU provides the following resource management capabilities:

- Per-GPU modes: monitor, manual, and auto, with support for multiple processes sharing one GPU.
- Full-card utilization, memory, temperature, per-process memory, task and lock status reporting.
- Memory tests, matrix compute workloads, and shadow training with ResNet18, ResNet50, and MobileNetV3 Small.
- Supplementary memory budgets computed from full-card memory targets, with safeguards for fast external memory growth, memory headroom thresholds, and temperature protection.
- Operation through FastAPI, a Textual TUI, and a unified command entry point, with policies and resource locks persisted as JSON.

> 中文文档见 [doc/README.zh-CN.md](doc/README.zh-CN.md)。

## Quickstart

### Hand the repository to an AI agent

Copy the GitHub repository link and send it, together with the prompt below, to an AI agent that supports terminal and SSH access. The target server can be the machine the agent runs on, or any SSH address you provide.

```text
Read the ElasticGPU GitHub repository README I provide, then deploy the project on the target Linux GPU server.
The repository link and target server connection details are in this message.

Complete the following steps directly and report the actual results.

1. Read the project code and dependencies; check Python, the NVIDIA driver, nvidia-smi, tmux,
   free disk space, the GPU list, and current processes.
2. Clone the repository into a suitable application directory. Set up a working Python environment
   for the service and worker, selecting torch, torchvision, and CUDA dependencies compatible with
   the server driver. Use the project .venv or a standalone Conda environment, and keep a
   reproducible record of the versions you installed.
3. Set the absolute worker_python path in config.json for the actual install location, and configure
   the project with the target server's GPU UUIDs, environment paths, and resource quotas.
4. Configure every discovered GPU as monitor mode initially, and verify each device UUID matches the
   target server. Configure max_seconds, max_budget_mib, reserve_mib, and the temperature and
   pressure thresholds so the TUI's default 300-second task fits within the duration limit.
5. Confirm 127.0.0.1:8766 is free. To use a different port, configure both the service listen port
   and the client ELASTICGPU_URL.
6. Run a CPU/simulated monitoring test, start the service, then verify health, GPU monitoring,
   the CLI help, and the TUI connection. Confirm the service keeps sampling after the TUI exits.
7. Run a bounded live test on a GPU I specify for a duration I specify; verify start, stop, and
   resource release. For shared-GPU tests, clearly distinguish test processes from existing
   business processes.
8. Verify resource locks, policy persistence, and service restart. Restore the final mode to the
   state we agreed on.
9. Report the install location, environment path, start and stop commands, test results, and any
   incomplete items.
```

### Environment and configuration at deploy time

You need Linux, the NVIDIA driver, a working `nvidia-smi`, Python 3.11 or later, and `tmux`. The training worker additionally needs a CUDA build of PyTorch and torchvision compatible with the target server driver.

The following commands create the service environment inside the repository:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Install a driver-compatible PyTorch, torchvision, and training dependencies. The project ships `requirements-gpu.txt` with pinned torch and torchvision versions; install it with:

```bash
.venv/bin/python -m pip install -r requirements-gpu.txt
```

The CUDA build and package index depend on the deploy machine. Test dependencies live in `requirements-test.txt`.

With Conda, refer to `environment.yml`. If the service and worker use different environments, write the worker environment's Python absolute path into `config.json`. The following command applies to the project `.venv`:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

path = Path("config.json")
config = json.loads(path.read_text())
config["worker_python"] = str(Path(".venv/bin/python").absolute())
config["allowed_gpu_uuids"] = []
config["devices"] = {}
config["max_seconds"] = 3600
path.write_text(json.dumps(config, indent=2) + "\n")
PY
```

This points the worker at the project environment and resets device configuration. After the first start, set modes for the target GPUs through the TUI or CLI. When redeploying an existing instance, check `runtime/policies.json` first: the full policy saved there overrides `config.json` on restart.

The unified entry point defaults to `.venv/bin/python`. When the service runs in a different environment, override it with an environment variable:

```bash
export ELASTICGPU_PYTHON=/absolute/path/to/environment/bin/python
```

### Starting and using

```bash
./elasticgpu server-start
./elasticgpu server-status
./elasticgpu status
./elasticgpu tui
```

The service listens on `127.0.0.1:8766` by default. The first start creates the private token `runtime/api.token`, which local clients read automatically. Swagger UI, ReDoc, and the OpenAPI page are disabled.

The TUI pages offer the following actions.

| Action | Where and how |
|---|---|
| View GPUs and processes | GPUs, Processes pages |
| Select a GPU | Select the device in the GPU table and press Enter; the action form fills automatically |
| Manual start | Fill in the parameters on the Benchmarks page and click Start once (manual mode) |
| Manual stop | Select a task in the task table, press Enter, then click Stop selected task next to the start button |
| Switch modes | Choose the GPU and mode on the Policies page, then click Apply mode and targets |
| Stop automatic tasks | Switch the selected GPU to monitor and apply; the service stops its own tasks on that card |
| Exit the interface | Ctrl+Q; the service keeps running |

The TUI's initial parameters are GPU 0, training, 300 seconds, ResNet18, batch size 16, and an automatic memory budget. Verify the selected device and current resource state before starting.

The unified entry point also handles service management and task operations:

```bash
./elasticgpu --help
./elasticgpu start --help
./elasticgpu policy --help

./elasticgpu tasks
./elasticgpu stop TASK_ID
./elasticgpu server-restart
./elasticgpu server-stop
```

`server-stop` and `server-restart` also stop the workers managed by the service. The service runs in a dedicated tmux session and survives SSH disconnects. Auto-start after a server reboot needs to be wired into the process manager the server actually uses.

## Architecture

```mermaid
flowchart TB
    TUI["Textual TUI"]
    CLI["CLI / elasticgpu entry point"]
    APP["External application"]
    API["FastAPI service<br/>token auth · REST · WebSocket"]
    MANAGER["Manager<br/>per-GPU modes · task lifecycle · resource locks"]
    MONITOR["Monitor thread<br/>sampling · history · pressure detection"]
    SCHEDULER["Auto policy<br/>idle window · budget · cooldown"]
    SMI["nvidia-smi<br/>full-card metrics · process list"]
    WORKER["Standalone PyTorch worker<br/>memory test · matrix compute · shadow training"]
    GPU["NVIDIA GPU<br/>shared by ElasticGPU and external apps"]
    CONFIG["config.json<br/>initial configuration"]
    STATE["runtime/<br/>policies · locks · token"]
    LOGS["logs/<br/>worker output"]

    TUI -->|"REST queries and actions"| API
    CLI -->|"REST queries and actions"| API
    APP -->|"REST / WebSocket"| API
    API --> MANAGER
    CONFIG --> MANAGER
    MANAGER <--> STATE
    MANAGER --> MONITOR
    MANAGER --> SCHEDULER
    MONITOR --> SMI
    SMI --> GPU
    SCHEDULER -->|"start conditions met"| MANAGER
    MANAGER -->|"start / stop"| WORKER
    WORKER --> GPU
    WORKER --> LOGS
    MONITOR -->|"triggers protective release"| MANAGER
```

`api.py` and `manager.py` run in the same service process; monitoring executes in a thread, and workers create CUDA contexts in separate child processes. The service does not depend on the TUI lifecycle.

Each node uses its own runtime directory and one Manager instance. Workers hold the instance lock and watch the service through Linux pidfd, terminating themselves if the service dies. The monitor and workers should run in namespaces that can see the same GPUs and processes.

## Modes and resource policy

| Mode | Behavior |
|---|---|
| monitor | Continuous sampling only; blocks starting own tasks on the card and stops the current own worker when switched to |
| manual | Accepts explicit start requests and runs until the requested duration or an early stop |
| auto | Dispatches bounded training tasks after a sustained low-utilization window, waits through cooldown after exit, then re-evaluates |

Resource locks are independent of modes. A locked GPU refuses new tasks until the holder releases it.

```bash
./elasticgpu policy --gpu 0 --mode manual

./elasticgpu policy --gpu 0 --mode auto \
  --target-memory-pct 80 --target-utilization-pct 80 \
  --model resnet18 --batch-size 16 \
  --idle-seconds 30 --cooldown-seconds 60

./elasticgpu policy --gpu 0 --mode monitor
```

### Memory budget

`budget_mib=0` means automatic calculation. The budget takes the smallest non-negative value among:

- Full-card target memory minus current full-card used memory.
- Current free memory minus `reserve_mib`.
- Remaining space below the memory protection threshold minus `reserve_mib`.
- The `max_budget_mib` configuration cap.

For example, if an external application already occupies about 40% of memory and the full-card target is 80%, the supplementary budget is about 40% of total memory, further constrained by the reserve and the configuration cap.

After completing the first training step, the training task may allocate extra tensors to top up memory usage. CUDA context and library overhead can exist outside the PyTorch allocator budget. Model, batch size, and subsequent activation allocations also affect actual usage.

`allocation_mib` only controls the buffer size of the memory test. Compute runs fixed-size matrix operations. For memory top-up and full model training, use training.

### Duration and utilization

Manual tasks run for the requested duration by default; the CLI and API keep an optional `steps` parameter for early termination. Automatic tasks are also bounded by the global duration and step limits.

`target_utilization_pct` is the low-utilization start threshold of auto mode. Tune the actual load through the model and batch size; the current implementation has no precise utilization closed-loop control.

### Yielding and recovery

Set `shared_gpu=true` to allow coexistence with external GPU processes. The service stops its own workers when:

- External process memory grows by `external_growth_mib`.
- Full-card memory usage reaches `memory_limit_pct`, or free memory drops below `reserve_mib`.
- An external process exists and full-card utilization jumps by `utilization_jump_pct`.
- Temperature exceeds the threshold, the device disappears, or monitoring fails.
- The user or an external application explicitly requests stop or release.

Yielding sends SIGTERM first, escalating to SIGKILL after a timeout. The release endpoint also verifies that own PIDs have disappeared from the NVIDIA process table. On verification failure it returns an error and keeps the resource lock; callers should wait for a successful result before allocating resources.

Sampling cannot guarantee yielding completes before another application instantly allocates a large amount of memory. Full-card utilization cannot be attributed to a specific process, so compute-spike protection can yield falsely. MIG, MPS, graphics workloads, and container namespaces need separate validation; benchmark starts currently reject MIG devices.

## External application integration

Applications can proactively call release before allocating resources, and unlock when done. Handle multiple GPUs separately and check the result of every request.

```bash
./elasticgpu release --gpu 0 --owner application-job-123
# Run the external application after release succeeds
./elasticgpu unlock --gpu 0 --owner application-job-123
```

The API prefix is `/api/v1`; both HTTP and WebSocket upgrade requests use `Authorization: Bearer <token>`.

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Health status and latest sample time |
| GET | /gpus, /gpus/{gpu} | GPU, process, budget, mode, and lock status |
| GET | /tasks | Active tasks plus the 200 most recent finished records |
| POST | /tasks/start | Start a task |
| POST | /tasks/{id}/stop | Stop a task |
| POST | /gpus/{gpu}/policy | Update and persist per-GPU mode and targets |
| POST | /gpus/{gpu}/release, /gpus/release-all | Release own tasks and lock |
| POST | /gpus/{gpu}/unlock, /gpus/unlock-all | Unlock by holder |
| GET | /policies | Full policy currently in effect |
| GET | /logs | The 200 most recent events |
| GET | /history | The 600 most recent in-memory samples |
| WebSocket | /monitor | Live monitoring snapshots |

The request below starts a 300-second training task:

```json
{
  "gpu": "0",
  "kind": "training",
  "seconds": 300,
  "budget_mib": 0,
  "model": "resnet18",
  "batch_size": 16
}
```

Policy update requests contain `mode`, `target_memory_pct`, `target_utilization_pct`, `model`, `batch_size`, `idle_seconds`, and `cooldown_seconds`. Keep the fields that should remain in effect; omitted fields fall back to model defaults. The TUI merges the current configuration when editing policies.

For remote access, use an SSH tunnel forwarding a local port to the server's `127.0.0.1:8766`. Point clients at the tunnel and a local private token file with `ELASTICGPU_URL` and `ELASTICGPU_TOKEN_FILE`. The token grants resource management rights over that instance; restrict file access accordingly.

## Configuration and files

| File or directory | Purpose |
|---|---|
| elasticgpu | Unified command entry point with automatic environment selection |
| api.py | FastAPI service and authentication |
| manager.py | Monitoring, tasks, policies, and locks |
| worker.py | Standalone PyTorch tasks |
| tui.py, cli.py | Interactive interface and command client |
| config.json | Initial policy and worker Python path |
| runtime/policies.json | Persisted full policy; overrides initial configuration on restart |
| runtime/locks.json | Persisted resource locks |
| runtime/api.token | Private API token |
| logs/ | Worker output, saved per task ID |
| tests/ | Automated test scripts |

When changing global configuration, handle any existing persisted policy and restart the service. Changes submitted through the per-GPU policy endpoints take effect immediately and are saved. Use `./elasticgpu policies` to confirm the values the service actually loaded.

Historical samples, finished tasks, and service events use bounded in-memory records. Worker output is written to disk; manage log space according to your site's requirements for long-running deployments.

## License

This project is released under the [MIT License](LICENSE).

Copyright (c) 2026 FallrainKing

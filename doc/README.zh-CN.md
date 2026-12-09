# ElasticGPU

ElasticGPU 是面向 Linux NVIDIA GPU 服务器的轻量资源管理工具。后台持续监控 GPU 和进程，通过 PyTorch 虚拟训练使用剩余资源，并在显存压力上升或外部应用请求资源时释放自有任务。

它适合通过 SSH 管理单台 GPU 服务器，也支持在没有统一调度器的环境中，由业务程序通过 API 动态申请让渡。后台、TUI 和 CLI 独立运行，退出终端界面后，后台继续监控和管理任务。

ElasticGPU 提供以下资源管理能力。

- 按 GPU 设置监控、手动和自动模式，支持多个进程共享一张 GPU。
- 展示整卡利用率、显存、温度、进程显存、任务和锁定状态。
- 运行显存测试、矩阵计算，以及 ResNet18、ResNet50、MobileNetV3 Small 虚拟训练。
- 根据整卡显存目标计算补充预算，支持外部显存快速增长、显存保护阈值和温度保护。
- 通过 FastAPI、Textual TUI 和统一命令入口操作，使用 JSON 保存策略与资源锁。

## Quickstart

### 把仓库链接交给智能体

复制当前 GitHub 仓库的链接，将它和下面这段话一起发送给支持终端与 SSH 操作的智能体。目标服务器可以是智能体当前所在机器，也可以是你提供的 SSH 地址。

```text
请阅读我提供的 ElasticGPU GitHub 仓库 README，并在目标 Linux GPU 服务器部署项目。
仓库链接和目标服务器连接方式由我在本消息中提供。

请直接完成以下工作，并报告实际执行结果。

1. 读取项目代码和依赖，检查 Python、NVIDIA 驱动、nvidia-smi、tmux、
   可用磁盘空间、GPU 列表和当前进程。
2. 将仓库克隆到合适的应用目录。为服务和 Worker 建立可用的 Python 环境，
   根据服务器驱动选择兼容的 torch、torchvision 和 CUDA 依赖。
   可以使用项目 .venv 或独立 Conda 环境，保留可重建环境的版本记录。
3. 根据实际安装位置设置 config.json 的 worker_python 绝对路径，
   并使用目标服务器的 GPU UUID、环境路径和资源配额配置项目。
4. 初始将发现的 GPU 配置为 monitor 模式，核对设备 UUID 与目标服务器一致。
   配置 max_seconds、max_budget_mib、reserve_mib、温度和压力阈值，
   确保界面默认的 300 秒任务在时长上限内。
5. 确认 127.0.0.1:8766 可用。需要更换端口时，同时配置后台监听端口
   和客户端 ELASTICGPU_URL。
6. 执行 CPU/模拟监控测试，启动后台，再验证健康状态、GPU 监控、
   CLI 帮助和 TUI 连接。确认退出 TUI 后后台仍在采样。
7. 使用我指定的 GPU 和时限进行有界实测，验证启动、停止和资源释放。
   共享卡测试应明确识别测试进程与现有业务进程的归属。
8. 验证资源锁、策略持久化和后台重启。将最终模式恢复为我们约定的状态。
9. 给出安装位置、环境路径、启动和停止命令、测试结果及尚未完成的部分。
```

### 部署时的环境与配置

需要 Linux、NVIDIA 驱动、可用的 `nvidia-smi`、Python 3.11 和 `tmux`。训练 Worker 需要与目标服务器驱动兼容的 CUDA 版 PyTorch 和 torchvision。

以下命令在仓库目录中创建服务环境。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

安装与驱动兼容的 PyTorch、torchvision 和训练依赖。项目提供 `requirements-gpu.txt`，其中固定了 torch 和 torchvision 的版本，可通过下列命令安装。CUDA 构建及软件源由部署机器的兼容性决定。

```bash
.venv/bin/python -m pip install -r requirements-gpu.txt
```

测试依赖在 `requirements-test.txt`。

使用 Conda 时可参考 `environment.yml`。如果服务与 Worker 使用不同环境，将 Worker 环境中的 Python 绝对路径写入 `config.json`。以下命令适用于项目 `.venv` 环境。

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

这段配置将 Worker 指向项目环境，并重置设备配置。首次启动后，可通过 TUI 或 CLI 为目标 GPU 设置模式。重新部署已有实例时，先检查 `runtime/policies.json`，该文件保存的完整策略会在重启时覆盖 `config.json`。

统一入口默认使用 `.venv/bin/python`。服务使用其他环境时，统一入口支持环境变量覆盖。

```bash
export ELASTICGPU_PYTHON=/absolute/path/to/environment/bin/python
```

### 启动和使用

```bash
./elasticgpu server-start
./elasticgpu server-status
./elasticgpu status
./elasticgpu tui
```

后台默认监听 `127.0.0.1:8766`。首次启动创建私有令牌 `runtime/api.token`，本机客户端自动读取。Swagger UI、ReDoc 和 OpenAPI 页面已关闭。

TUI 各页面提供以下操作。

| 操作 | 位置与步骤 |
|---|---|
| 查看 GPU 和进程 | GPUs、Processes 页面 |
| 选择 GPU | 在 GPU 表中选中设备并按 Enter，自动填入操作表单 |
| 手动启动 | Benchmarks 页面填写参数，点击 Start once (manual mode) |
| 手动停止 | 在任务表选中任务并按 Enter，然后点击启动按钮旁的 Stop selected task |
| 切换模式 | Policies 页面选择 GPU 和模式，点击 Apply mode and targets |
| 关闭自动任务 | 将所选 GPU 切换为 monitor 并应用，后台会停止该卡自有任务 |
| 退出界面 | Ctrl+Q，后台继续运行 |

当前 TUI 的初始参数为 GPU 0、training、300 秒、ResNet18、batch size 16，以及自动显存预算。启动前应核对所选设备及当前资源状态。

统一入口同时支持后台管理和任务操作。

```bash
./elasticgpu --help
./elasticgpu start --help
./elasticgpu policy --help

./elasticgpu tasks
./elasticgpu stop TASK_ID
./elasticgpu server-restart
./elasticgpu server-stop
```

`server-stop` 和 `server-restart` 会结束后台管理的 Worker。后台通过专用 tmux 会话运行，可跨 SSH 断开继续工作。服务器重启后的自动启动需要接入服务器实际使用的进程管理方式。

## 架构

```mermaid
flowchart TB
    TUI["Textual TUI"]
    CLI["CLI / elasticgpu 统一入口"]
    APP["外部应用"]
    API["FastAPI 后台入口<br/>令牌认证 · REST · WebSocket"]
    MANAGER["Manager<br/>每卡模式 · 任务生命周期 · 资源锁"]
    MONITOR["监控线程<br/>采样 · 历史 · 压力判断"]
    SCHEDULER["自动策略<br/>空闲窗口 · 预算 · 冷却"]
    SMI["nvidia-smi<br/>整卡指标 · 进程列表"]
    WORKER["独立 PyTorch Worker<br/>显存测试 · 矩阵计算 · 虚拟训练"]
    GPU["NVIDIA GPU<br/>ElasticGPU 与外部应用共享"]
    CONFIG["config.json<br/>初始配置"]
    STATE["runtime/<br/>策略 · 锁 · 令牌"]
    LOGS["logs/<br/>Worker 输出"]

    TUI -->|"REST 查询和操作"| API
    CLI -->|"REST 查询和操作"| API
    APP -->|"REST / WebSocket"| API
    API --> MANAGER
    CONFIG --> MANAGER
    MANAGER <--> STATE
    MANAGER --> MONITOR
    MANAGER --> SCHEDULER
    MONITOR --> SMI
    SMI --> GPU
    SCHEDULER -->|"满足启动条件"| MANAGER
    MANAGER -->|"启动 / 停止"| WORKER
    WORKER --> GPU
    WORKER --> LOGS
    MONITOR -->|"触发保护性释放"| MANAGER
```

`api.py` 与 `manager.py` 在同一个后台服务进程中运行，监控在线程中执行，Worker 通过独立子进程创建 CUDA 上下文。后台不依赖 TUI 的生命周期。

每个节点使用独立的运行目录和一个 Manager 实例。Worker 持有实例锁，并通过 Linux pidfd 观察后台存活状态，后台异常退出后结束自身进程。监控器和 Worker 应位于能对应观察 GPU 与进程的命名空间中。

## 模式与资源策略

| 模式 | 行为 |
|---|---|
| monitor | 持续采样，禁止该卡启动自有任务，切换到此模式时停止当前自有 Worker |
| manual | 接收显式启动请求，运行到设定时长或提前停止 |
| auto | 满足低利用率持续时间后派发有限训练任务，退出后等待冷却，再评估是否继续派发 |

资源锁独立于模式。已锁定的 GPU 禁止启动新任务，直到持有者解锁。

```bash
./elasticgpu policy --gpu 0 --mode manual

./elasticgpu policy --gpu 0 --mode auto \
  --target-memory-pct 80 --target-utilization-pct 80 \
  --model resnet18 --batch-size 16 \
  --idle-seconds 30 --cooldown-seconds 60

./elasticgpu policy --gpu 0 --mode monitor
```

### 显存预算

`budget_mib=0` 表示自动计算。预算取以下约束的最小可用值，并限制为非负值。

- 整卡目标显存减去当前整卡已用显存。
- 当前空闲显存减去 `reserve_mib`。
- 显存保护阈值以下的剩余空间减去 `reserve_mib`。
- `max_budget_mib` 配置上限。

例如，外部应用已占用约 40% 显存，整卡目标为 80% 时，补充预算约为总显存的 40%，还需满足预留空间和配置上限。

训练任务在完成首个训练步骤后，可分配额外张量补充显存占用。PyTorch 分配器预算之外仍可能存在 CUDA 上下文和库的开销。模型、batch size 和后续激活分配也会影响实际占用。

`allocation_mib` 只控制 memory 测试的缓冲区大小。compute 执行固定规模的矩阵运算。显存补充与完整模型训练请使用 training。

### 运行时长与利用率

手动任务默认按时长运行，CLI 和 API 保留可选 `steps` 参数以支持提前结束。自动任务同时受到全局时长和步数上限约束。

`target_utilization_pct` 是自动模式的低利用率启动阈值。实际负载通过模型和 batch size 调整，当前实现尚无精确的利用率闭环控制。

### 让渡与恢复

设置 `shared_gpu=true` 可允许与外部 GPU 进程共存。后台根据以下条件停止自有 Worker。

- 外部进程显存增长达到 `external_growth_mib`。
- 整卡显存占用达到 `memory_limit_pct`，或剩余显存低于 `reserve_mib`。
- 存在外部进程时，整卡利用率增长达到 `utilization_jump_pct`。
- 温度超过阈值、设备消失或监控异常。
- 用户或外部应用主动请求停止、释放。

让渡先发送 SIGTERM，超时后升级为 SIGKILL。释放接口还会核验自有 PID 已从 NVIDIA 进程表消失。核验失败时返回错误并保留资源锁，调用方应等待成功结果后再分配资源。

采样无法保证在其他应用瞬间大幅分配显存之前完成让渡。整卡利用率也无法准确归属到某个进程，算力突增保护存在误让渡可能。MIG、MPS、图形任务及容器命名空间需要单独验证，当前基准启动拒绝 MIG 设备。

## 外部应用接入

应用可以在分配资源前主动调用释放，完成任务后解锁。多个 GPU 应分别处理，并检查每次请求的返回结果。

```bash
./elasticgpu release --gpu 0 --owner application-job-123
# 在释放成功后运行外部应用
./elasticgpu unlock --gpu 0 --owner application-job-123
```

API 前缀为 `/api/v1`，HTTP 与 WebSocket 升级请求均使用 `Authorization: Bearer <token>`。

| 方法 | 路径 | 功能 |
|---|---|---|
| GET | /health | 健康状态与最近采样时间 |
| GET | /gpus、/gpus/{gpu} | GPU、进程、预算、模式和锁状态 |
| GET | /tasks | 活动任务及最近 200 条完成记录 |
| POST | /tasks/start | 启动任务 |
| POST | /tasks/{id}/stop | 停止任务 |
| POST | /gpus/{gpu}/policy | 更新并持久化每卡模式及目标 |
| POST | /gpus/{gpu}/release、/gpus/release-all | 释放自有任务并加锁 |
| POST | /gpus/{gpu}/unlock、/gpus/unlock-all | 按持有者解锁 |
| GET | /policies | 后台当前生效的完整配置 |
| GET | /logs | 最近 200 条事件 |
| GET | /history | 内存中的最近 600 次采样 |
| WebSocket | /monitor | 实时监控快照 |

下面的请求会启动一个 300 秒的训练任务。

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

策略更新请求包含 `mode`、`target_memory_pct`、`target_utilization_pct`、`model`、`batch_size`、`idle_seconds` 和 `cooldown_seconds`。调用时保留需要继续生效的字段，省略字段会采用模型默认值。TUI 修改策略时会合并当前配置。

远程访问可使用 SSH 隧道，将本地端口转发至服务器的 `127.0.0.1:8766`。客户端通过 `ELASTICGPU_URL` 和 `ELASTICGPU_TOKEN_FILE` 指向隧道及本地私有令牌文件。令牌授予该实例的资源管理权限，应限制文件访问。

## 配置与文件

| 文件或目录 | 用途 |
|---|---|
| elasticgpu | 自动选择环境的统一命令入口 |
| api.py | FastAPI 服务与鉴权 |
| manager.py | 监控、任务、策略和锁 |
| worker.py | 独立 PyTorch 任务 |
| tui.py、cli.py | 交互界面和命令客户端 |
| config.json | 初始策略和 Worker Python 路径 |
| runtime/policies.json | 持久化的完整策略，重启时覆盖初始配置 |
| runtime/locks.json | 持久化资源锁 |
| runtime/api.token | 私有 API 令牌 |
| logs/ | 按任务 ID 保存的 Worker 输出 |
| tests/ | 自动化测试脚本 |

修改全局配置时，需要同步处理已有持久化策略并重启后台。通过每卡策略接口提交的变更立即生效并保存。先用 `./elasticgpu policies` 确认后台实际加载的值。

历史采样、已结束任务和服务事件使用有界内存记录。Worker 输出保存在磁盘，长期运行时应按站点要求管理日志空间。

## 开源许可

本项目基于 [MIT License](../LICENSE) 开源。

Copyright (c) 2026 FallrainKing

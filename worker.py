"""Single-process, finite PyTorch benchmarks. Imported PyTorch stays in this worker."""
import argparse
import ctypes
import platform
import json
import itertools
import os
import select
import signal
import threading
import time


class DeadlineReached(Exception):
    pass


def finish_at_deadline(_signum, _frame):
    raise DeadlineReached()


def iterations(steps):
    return range(steps) if steps else itertools.count()


def arm_lifetime(parent, seconds):
    if parent <= 1 or os.getppid() != parent:
        raise SystemExit("benchmark manager exited")
    if hasattr(os, "pidfd_open"):
        parent_fd = os.pidfd_open(parent)
    else:
        if platform.system() != "Linux" or platform.machine() not in {"x86_64", "aarch64"}:
            raise SystemExit("GPU workers require Linux pidfd support")
        libc = ctypes.CDLL(None, use_errno=True)
        parent_fd = libc.syscall(434, parent, 0)
        if parent_fd < 0:
            raise OSError(ctypes.get_errno(), "pidfd_open failed")
    if os.getppid() != parent:
        os.close(parent_fd)
        raise SystemExit("benchmark manager exited")
    threading.Thread(target=watch_parent, args=(parent_fd,), daemon=True).start()
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def watch_parent(parent_fd):
    poller = select.poll()
    poller.register(parent_fd, select.POLLIN)
    poller.poll()
    os.kill(os.getpid(), signal.SIGKILL)


def run(torch, args, device):
    if args.kind == "memory":
        size = args.allocation_mib * 1024**2
        buffer = torch.empty(size, dtype=torch.uint8, device=device)
        for _ in iterations(args.steps):
            buffer.fill_(1)
            torch.cuda.synchronize(device)
        return

    if args.kind == "compute":
        lhs = torch.randn((1024, 1024), device=device)
        rhs = torch.randn_like(lhs)
        result = torch.empty_like(lhs)
        for _ in iterations(args.steps):
            torch.mm(lhs, rhs, out=result)
            torch.cuda.synchronize(device)
        return

    from torchvision.models import get_model
    model = get_model(args.model, weights=None).to(device)
    data = torch.randn((args.batch_size, 3, 224, 224), device=device)
    labels = torch.randint(1000, (args.batch_size,), device=device)
    padding = None
    for step in iterations(args.steps):
        model.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(data), labels)
        loss.backward()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(parameter.grad, alpha=-0.01)
        torch.cuda.synchronize(device)
        if step == 0 and args.fill_budget:
            spare = args.budget_mib * 1024**2 - torch.cuda.memory_reserved(device) - 512 * 1024**2
            if spare > 0:
                padding = torch.empty(spare, dtype=torch.uint8, device=device)
                padding.fill_(0)
                torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("memory", "compute", "training"))
    for flag in ("parent", "seconds", "steps", "budget-mib", "allocation-mib"):
        parser.add_argument(f"--{flag}", type=int, required=True)
    parser.add_argument("--fill-budget", action="store_true")
    parser.add_argument("--model", choices=("resnet18", "resnet50", "mobilenet_v3_small"), default="resnet18")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if not (1 <= args.seconds <= 86400 and 0 <= args.steps <= 1000
            and 256 <= args.budget_mib <= 131072 and 1 <= args.allocation_mib <= 131072):
        parser.error("benchmark exceeds hard limits")
    if args.kind == "memory" and args.allocation_mib > args.budget_mib:
        parser.error("allocation exceeds allocator budget")
    if not os.environ.get("ELASTICGPU_GPU_UUID", "").startswith("GPU-") or not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        parser.error("a single GPU index and tracking UUID must be set by the manager")
    arm_lifetime(args.parent, args.seconds)
    signal.signal(signal.SIGALRM, finish_at_deadline)

    import torch

    device = torch.device("cuda:0")
    if torch.cuda.device_count() != 1:
        raise SystemExit("exactly one CUDA device must be visible")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.budget_mib * 1024**2 / total), device)
    start = time.perf_counter()
    run(torch, args, device)
    print(json.dumps({"kind": args.kind, "steps": args.steps,
                      "elapsed_seconds": time.perf_counter() - start,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)}))


if __name__ == "__main__":
    try:
        main()
    except DeadlineReached:
        print(json.dumps({"result": "duration completed"}))

"""Command-line client for ElasticGPU. The client uses only the standard library."""
import argparse
import http.client
import json
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
DEFAULT_PORT = 8766
BENCHMARKS = ("memory", "compute", "training")


class APIError(Exception):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self, url=None, token_file=None):
        self.url = (url or os.environ.get("ELASTICGPU_URL", f"http://127.0.0.1:{DEFAULT_PORT}")).rstrip("/")
        endpoint = urlsplit(self.url)
        if (endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"}
                or endpoint.username or endpoint.password or endpoint.path
                or endpoint.query or endpoint.fragment):
            raise APIError("use an HTTP loopback URL, with an SSH tunnel for remote access")
        self.token_file = Path(token_file or os.environ.get(
            "ELASTICGPU_TOKEN_FILE", ROOT / "runtime" / "api.token"
        )).expanduser()
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def call(self, path, payload=None):
        try:
            try:
                token = self.token_file.read_text().strip()
            except FileNotFoundError as exc:
                raise APIError(
                    f"API token missing: {self.token_file}. Start the ElasticGPU API first."
                ) from exc
            headers = {"Authorization": f"Bearer {token}"}
            data = None
            if payload is not None:
                headers["Content-Type"] = "application/json"
                data = json.dumps(payload).encode("utf-8")
            request = Request(f"{self.url}/api/v1/{path}", data=data, headers=headers)
            with self.opener.open(request, timeout=40) as response:
                return json.load(response)
        except HTTPError as exc:
            try:
                detail = json.load(exc).get("detail")
            except (ValueError, OSError):
                detail = exc.reason
            raise APIError(f"HTTP {exc.code}: {detail}") from exc
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise APIError(str(exc)) from exc

    def handoff(self, operation, gpu, owner):
        path = f"gpus/{operation}-all" if gpu is None else f"gpus/{quote(gpu, safe='')}/{operation}"
        return self.call(path, {"owner": owner})

    def stop(self, task_id):
        return self.call(f"tasks/{quote(task_id, safe='')}/stop", {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url")
    parser.add_argument("--token-file", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status")
    status.add_argument("--gpu")
    for command in ("health", "tasks", "policies", "logs"):
        commands.add_parser(command)
    monitor = commands.add_parser("monitor")
    monitor.add_argument("--interval", type=float, default=2)
    policy = commands.add_parser("policy")
    policy.add_argument("--gpu", required=True)
    policy.add_argument("--mode", choices=("monitor", "manual", "auto"), required=True)
    policy.add_argument("--target-memory-pct", type=float, default=80)
    policy.add_argument("--target-utilization-pct", type=int, default=80)
    policy.add_argument("--model", choices=("resnet18", "resnet50", "mobilenet_v3_small"), default="resnet18")
    policy.add_argument("--batch-size", type=int, default=32)
    policy.add_argument("--idle-seconds", type=float, default=30)
    policy.add_argument("--cooldown-seconds", type=float, default=60)
    start = commands.add_parser("start")
    start.add_argument("--gpu", required=True)
    start.add_argument("--kind", choices=BENCHMARKS, required=True)
    start.add_argument("--model", choices=("resnet18", "resnet50", "mobilenet_v3_small"), default="resnet18")
    start.add_argument("--batch-size", type=int, default=32)
    start.add_argument("--seconds", type=int, default=30)
    start.add_argument("--steps", type=int, default=None, help="optional early step limit; default runs for the requested duration")
    start.add_argument("--budget-mib", type=int, default=0, help="0 calculates from the GPU memory target")
    start.add_argument("--allocation-mib", type=int, default=64)
    stop = commands.add_parser("stop")
    stop.add_argument("task_id")
    for operation in ("release", "unlock"):
        command = commands.add_parser(operation)
        target = command.add_mutually_exclusive_group(required=True)
        target.add_argument("--gpu")
        target.add_argument("--all", action="store_true")
        command.add_argument("--owner", default="operator")
    args = parser.parse_args()
    try:
        client = Client(args.url, args.token_file)
        if args.command == "monitor":
            if not 0.25 <= args.interval <= 60:
                parser.error("--interval must be between 0.25 and 60 seconds")
            while True:
                print(json.dumps(client.call("gpus")), flush=True)
                time.sleep(args.interval)
        elif args.command == "status":
            result = client.call(f"gpus/{quote(args.gpu, safe='')}" if args.gpu else "gpus")
        elif args.command == "policy":
            payload = {key: value for key, value in vars(args).items()
                       if key not in {"command", "url", "token_file", "gpu"}}
            result = client.call(f"gpus/{quote(args.gpu, safe='')}/policy", payload)
        elif args.command == "start":
            payload = {key: value for key, value in vars(args).items()
                       if key not in {"command", "url", "token_file"}}
            result = client.call("tasks/start", payload)
        elif args.command == "stop":
            result = client.stop(args.task_id)
        elif args.command in {"release", "unlock"}:
            result = client.handoff(args.command, args.gpu, args.owner)
        else:
            result = client.call(args.command)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except KeyboardInterrupt:
        return 130
    except APIError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

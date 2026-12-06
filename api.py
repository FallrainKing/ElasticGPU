"""Loopback HTTP API for ElasticGPU."""
import argparse
import asyncio
import logging
import os
import re
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, WebSocket
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.websockets import WebSocketDisconnect

from cli import DEFAULT_PORT
from manager import ROOT, Benchmark, ControlError, DevicePolicy, Manager, Policy

PREFIX = "/api/v1"


class LockRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    owner: str = Field(default="operator", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}$")


def read_or_create_token(path):
    if not path.exists():
        try:
            with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
                stream.write(secrets.token_urlsafe(32) + "\n")
        except FileExistsError:
            pass
    if path.stat().st_mode & 0o077:
        raise RuntimeError(f"{path} must be private (chmod 600)")
    token = path.read_text().strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        raise RuntimeError(f"invalid bearer token in {path}")
    return token


def create_app(manager, token=None):
    @asynccontextmanager
    async def lifespan(app):
        manager.open()
        try:
            app.state.token = token or read_or_create_token(manager.state_dir / "api.token")
            yield
        finally:
            await run_in_threadpool(manager.close)

    app = FastAPI(
        title="ElasticGPU", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan,
    )

    def allowed(header):
        expected = f"Bearer {app.state.token}"
        return bool(header and secrets.compare_digest(header.encode(), expected.encode()))

    def authorize(authorization: str | None = Header(default=None)):
        if not allowed(authorization):
            raise HTTPException(401, "valid bearer token required", headers={"WWW-Authenticate": "Bearer"})

    @app.exception_handler(ControlError)
    async def control_error(_request: Request, exc: ControlError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    rest = APIRouter(prefix=PREFIX, dependencies=[Depends(authorize)])

    @rest.get("/health")
    def health():
        return manager.health()

    @rest.get("/gpus")
    def gpus():
        return manager.inventory()

    @rest.post("/gpus/release-all")
    def release_all(request: LockRequest):
        return manager.release(None, request.owner)

    @rest.post("/gpus/unlock-all")
    def unlock_all(request: LockRequest):
        return manager.unlock(None, request.owner)

    @rest.get("/gpus/{gpu}")
    def gpu_status(gpu: str):
        return manager.inventory(gpu)

    @rest.post("/gpus/{gpu}/release")
    def release(gpu: str, request: LockRequest):
        return manager.release(gpu, request.owner)

    @rest.post("/gpus/{gpu}/unlock")
    def unlock(gpu: str, request: LockRequest):
        return manager.unlock(gpu, request.owner)

    @rest.get("/tasks")
    def tasks():
        return manager.tasks()

    @rest.post("/tasks/start", status_code=201)
    def start(request: Benchmark):
        return manager.start(request)

    @rest.post("/tasks/{task_id}/stop")
    def stop(task_id: str):
        return manager.stop(task_id)

    @rest.get("/policies")
    def policies():
        return manager.policy.model_dump()

    @rest.post("/gpus/{gpu}/policy")
    def set_policy(gpu: str, request: DevicePolicy):
        return manager.set_device_policy(gpu, request)

    @rest.get("/history")
    def history():
        with manager.guard:
            return list(manager.history)

    @rest.get("/logs")
    def logs():
        return manager.event_log()

    @app.websocket(PREFIX + "/monitor")
    async def monitor(socket: WebSocket):
        if not allowed(socket.headers.get("authorization")):
            await socket.close(code=1008)
            return
        await socket.accept()
        while True:
            try:
                snapshot = await run_in_threadpool(manager.inventory)
                await socket.send_json({"gpus": snapshot})
            except ControlError as exc:
                await socket.send_json({"error": str(exc)})
            except (OSError, WebSocketDisconnect):
                return
            try:
                message = await asyncio.wait_for(
                    socket.receive(), timeout=manager.policy.monitor_interval_seconds,
                )
            except asyncio.TimeoutError:
                continue
            if message["type"] == "websocket.disconnect":
                return

    app.include_router(rest)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    policy = Policy.model_validate_json(args.config.read_text())
    manager = Manager(policy, ROOT / "runtime", ROOT / "logs")
    uvicorn.run(create_app(manager), host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from platform_core import Conflict, Missing, ProtocolError, now_ms

FRONTEND = Path(__file__).resolve().parent / "frontend"

try:
    from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeoutError
except ImportError:
    REDIS_FAILURES = ()
else:
    REDIS_FAILURES = (RedisConnectionError, RedisTimeoutError)


def create_app(platform, refresh_hz, services=None, *, local_scenario=None):
    @asynccontextmanager
    async def lifespan(app):
        if services:
            services.start()
        try:
            yield
        finally:
            if services:
                services.close()

    app = FastAPI(title="南湖虚实融合测试平台", lifespan=lifespan)
    app.mount("/assets", StaticFiles(directory=FRONTEND), name="assets")

    @app.exception_handler(ProtocolError)
    async def protocol_error(_request, error):
        code = 404 if isinstance(error, Missing) else 409 if isinstance(error, Conflict) else 422
        return JSONResponse({"detail": str(error)}, status_code=code)

    async def redis_unavailable(_request, _error):
        return JSONResponse({"detail": "Redis is temporarily unavailable"}, status_code=503)

    for error_type in REDIS_FAILURES:
        app.add_exception_handler(error_type, redis_unavailable)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/vehicles")
    def vehicles():
        devices = platform.devices()
        return [{"vehicle_id": platform.vehicle_id, "map_id": platform.map_id,
                 "online": devices["VEHICLE"]["online"], "devices": devices,
                 "max_background": platform.max_background, "staged": platform.staged,
                 **({"local_scenario": local_scenario} if local_scenario else {})}]

    @app.get("/api/vehicles/{vehicle_id}/state")
    def vehicle_state(vehicle_id: str):
        if vehicle_id != platform.vehicle_id:
            raise Missing("Vehicle does not exist")
        command = platform.current()
        return {"vehicle_id": vehicle_id, "devices": platform.devices(),
                "ego": platform.snapshot(command["task_id"])["ego"] if command else None}

    @app.get("/api/tasks")
    def tasks():
        return platform.tasks()

    @app.post("/api/tasks", status_code=201)
    def create(payload: dict):
        return platform.create(payload)

    @app.get("/api/tasks/active")
    def active_task():
        return platform.active_snapshot()

    @app.post("/api/tasks/dispatch", status_code=201)
    def create_and_dispatch(payload: dict):
        return platform.create(payload, dispatch=True)

    @app.post("/api/tasks/{task_id}/end")
    def end_current_task(task_id: str):
        return platform.end_current(task_id)

    @app.post("/api/tasks/{task_id}/control-ready")
    def control_ready(task_id: str, payload: dict):
        return platform.control_ready(task_id, payload.get("vehicle_id"), payload.get("command_seq"))

    @app.get("/api/tasks/{task_id}/global-plan")
    def global_plan(task_id: str):
        return platform.global_plan(task_id)

    @app.post("/api/tasks/{task_id}/global-plan")
    def save_global_plan(task_id: str, payload: dict):
        return platform.save_global_plan(task_id, payload)

    @app.post("/api/tasks/{task_id}/control-telemetry", status_code=204)
    def save_control_telemetry(task_id: str, payload: dict):
        platform.save_control_telemetry(task_id, payload)

    @app.post("/api/tasks/{task_id}/{action}")
    def dispatch(task_id: str, action: str):
        return platform.command(task_id, action)

    @app.get("/api/tasks/{task_id}")
    def task(task_id: str):
        return platform.snapshot(task_id)

    @app.get("/api/tasks/{task_id}/history")
    def history(task_id: str, limit: int = 600):
        if not 1 <= limit <= platform.history_limit:
            raise ProtocolError(f"History limit must be between 1 and {platform.history_limit}")
        return platform.history(task_id, limit)

    def dashboard_state(task_id):
        return {**platform.snapshot(task_id), "devices": platform.devices(), "web_timestamp": now_ms()}

    @app.get("/events/dashboard/{task_id}")
    async def dashboard_events(task_id: str):
        first = await run_in_threadpool(dashboard_state, task_id)

        async def events():
            clock = asyncio.get_running_loop()
            deadline = clock.time()
            state = first
            try:
                while True:
                    yield "data: " + json.dumps(state, separators=(",", ":"), ensure_ascii=False) + "\n\n"
                    deadline = max(deadline + 1 / refresh_hz, clock.time())
                    await asyncio.sleep(deadline - clock.time())
                    state = await run_in_threadpool(dashboard_state, task_id)
            except REDIS_FAILURES:
                return

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.websocket("/ws/dashboard/{task_id}")
    async def dashboard(socket: WebSocket, task_id: str):
        await socket.accept()
        try:
            while True:
                await socket.send_json(await run_in_threadpool(dashboard_state, task_id))
                try:
                    incoming = await asyncio.wait_for(socket.receive(), timeout=1 / refresh_hz)
                except asyncio.TimeoutError:
                    continue
                if incoming["type"] == "websocket.disconnect":
                    break
                await asyncio.sleep(1 / refresh_hz)
        except Missing:
            await socket.close(code=1008, reason="Unknown task")
        except REDIS_FAILURES:
            await socket.close(code=1013, reason="Redis is temporarily unavailable")
        except WebSocketDisconnect:
            pass

    return app

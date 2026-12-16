"""Check the Redis link and exercise a two-host CSV replay."""
import argparse
import json
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from platform_core import now_ms
from run_platform import ROOT, read_config, redis_connection_url
from storage import RedisStore


class TestFailure(RuntimeError):
    pass


def check_replay_hosts(devices, scene=None):
    vehicle, worker = devices.get("VEHICLE", {}), devices.get("CARLA", {})
    if not vehicle.get("online") or not worker.get("online"):
        raise TestFailure("Both VEHICLE and CARLA heartbeats must be online.")
    if vehicle.get("mode") != "csv":
        raise TestFailure("The vehicle agent must be running in CSV replay mode.")
    if worker.get("mode") not in ("demo", "carla", "cosim"):
        raise TestFailure("The worker must be running in demo, CARLA or co-simulation mode.")
    if scene is not None and worker["mode"] != scene:
        raise TestFailure(f"Expected {scene} Worker, got {worker['mode']}.")
    a, b = vehicle.get("hostname"), worker.get("hostname")
    if not a or not b or a.casefold() == b.casefold():
        raise TestFailure("Agent and worker must report two different hostnames. Restart both with the updated code.")
    return a, b


def linked_sample(state, count, scene=None):
    ego, background = state.get("ego"), state.get("background")
    if (state["status"] == "RUNNING" and ego and background
            and len(background["vehicles"]) == count
            and 0 < background.get("ego_seq", 0) <= ego["seq"]):
        if scene and background.get("scene") != scene:
            return None
        if scene == "cosim" and any(not actor.get("sumo_id") for actor in background["vehicles"]):
            return None
        return ego["seq"], background["seq"]
    return None


def redis_probe(config):
    from redis.exceptions import RedisError

    settings = config["redis"]
    store = RedisStore(redis_connection_url(config),
                       settings["key_prefix"], settings["channel_prefix"])
    try:
        if not store.client.ping():
            raise TestFailure("Redis did not reply to PING.")
        sent = now_ms()
        seconds, micros = store.client.time()
        received = now_ms()
    except RedisError as error:
        raise TestFailure(f"Redis probe failed: {type(error).__name__}.") from None
    finally:
        store.client.close()
    redis_time = seconds * 1000 + micros // 1000
    offset = redis_time - (sent + received) // 2
    return {"redis": "PONG", "redis_minus_local_ms": offset, "clock_probe_rtt_ms": received - sent}


def client(base):
    def request(path, method="GET", payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = Request(base.rstrip("/") + path, data, {"Content-Type": "application/json"}, method=method)
        try:
            with urlopen(req, timeout=4) as response:
                return json.load(response)
        except HTTPError as error:
            try:
                message = json.load(error).get("detail", error.reason)
            except ValueError:
                message = error.reason
            raise TestFailure(f"{path}: HTTP {error.code}, {message}") from None
        except (URLError, TimeoutError) as error:
            raise TestFailure(f"{path}: {error}") from None
    return request


def wait_for(request, path, predicate, timeout, failure=None):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        state = request(path)
        if failure and state["status"] in failure:
            raise TestFailure(f"{path}: {state['status']} {state.get('agents')}")
        result = predicate(state)
        if result:
            return result
        time.sleep(0.15)
    raise TestFailure(f"{path}: expected state did not arrive within {timeout:g}s.")


def smoke(api, config, count, timeout, scene=None):
    request = client(api)
    vehicle = next((row for row in request("/api/vehicles") if row["vehicle_id"] == config["vehicle_id"]), None)
    if not vehicle or vehicle["map_id"] != config["map_id"]:
        raise TestFailure("The Web backend vehicle or map does not match the local configuration.")
    agent_host, worker_host = check_replay_hosts(vehicle["devices"], scene)
    worker_mode = vehicle["devices"]["CARLA"]["mode"]
    frame_source = scene or ("cosim" if worker_mode == "cosim" else None)
    task = request("/api/tasks", "POST", {
        "vehicle_id": vehicle["vehicle_id"], "map_id": vehicle["map_id"],
        "start": {"latitude": 30.51456575, "longitude": 114.331905},
        "destination": {"latitude": 30.514531, "longitude": 114.33263153},
        "background": {"vehicle_count": count,
                       "generation_mode": "sumo" if worker_mode == "cosim" else "traffic_manager"},
    })
    path = "/api/tasks/" + task["task_id"]
    stage = bool(vehicle.get("staged"))
    command = request(path + ("/dispatch" if stage else "/start"), "POST")
    stopped = False
    try:
        terminal = {"FAILED", "COMPLETED", "CANCELLED"}
        if stage:
            wait_for(request, path, lambda state: state["status"] == "READY", timeout, terminal)
            request(path + "/control-ready", "POST", {
                "vehicle_id": vehicle["vehicle_id"], "command_seq": command["seq"],
            })
        first = wait_for(request, path, lambda state: linked_sample(state, count, frame_source), timeout, terminal)

        def advanced(state):
            current = linked_sample(state, count, frame_source)
            return current if current and all(new - old >= 10 for new, old in zip(current, first)) else None

        last = wait_for(request, path, advanced, timeout, terminal)
    finally:
        state = request(path)
        if state["status"] not in ("COMPLETED", "CANCELLED"):
            request(path + "/stop", "POST")
            wait_for(request, path, lambda state: state["status"] == "CANCELLED"
                     and state["ego"] is None and state["background"] is None, timeout)
            stopped = True
    if not stopped:
        raise TestFailure(f"{path}: the task ended before the test could verify stop confirmations.")
    return {"task_id": task["task_id"], "agent_host": agent_host, "worker_host": worker_host,
            "ego_seq_delta": last[0] - first[0], "background_seq_delta": last[1] - first[1],
            "background_count": count, "worker_scene": worker_mode, "stop": "confirmed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=("redis", "smoke"))
    parser.add_argument("--config", default=ROOT / "config.json")
    parser.add_argument("--api")
    parser.add_argument("--count", default=1, type=int)
    parser.add_argument("--timeout", default=15, type=float)
    parser.add_argument("--scene", choices=("demo", "carla", "cosim"), help="Require this Worker and frame source")
    args = parser.parse_args()
    config = read_config(args.config)
    if not 0 <= args.count <= config["max_background"] or args.timeout <= 0:
        parser.error("Invalid background vehicle count or timeout")
    try:
        result = (redis_probe(config) if args.test == "redis" else
                  smoke(args.api or config["agent"].get("web_url", "http://127.0.0.1:8765"),
                        config, args.count, args.timeout, args.scene))
    except (TestFailure, ImportError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

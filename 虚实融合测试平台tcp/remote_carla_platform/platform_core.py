import math
import time
from numbers import Real
from socket import gethostname
from uuid import uuid4

from storage import MemoryStore, Update


class ProtocolError(ValueError):
    pass


class Missing(ProtocolError):
    pass


class Conflict(ProtocolError):
    pass


def now_ms():
    return time.time_ns() // 1_000_000


def number(value, name, minimum=-math.inf, maximum=math.inf):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not minimum <= value <= maximum):
        raise ProtocolError(f"Invalid {name}")
    try:
        result = float(value)
    except OverflowError:
        raise ProtocolError(f"Invalid {name}") from None
    if not math.isfinite(result):
        raise ProtocolError(f"Invalid {name}")
    return result


def point(value):
    if not isinstance(value, dict):
        raise ProtocolError("Position must contain latitude and longitude")
    result = {
        "latitude": number(value.get("latitude"), "latitude", -90, 90),
        "longitude": number(value.get("longitude"), "longitude", -180, 180),
    }
    if value.get("altitude") is not None:
        result["altitude"] = number(value["altitude"], "altitude")
    return result


def integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ProtocolError(f"Invalid {name}")
    return value


def task_key(task_id):
    return "task:" + task_id


def envelope(command, message_type, seq, timestamp):
    return {
        "protocol_version": "2.0", "type": message_type,
        "task_id": command["task_id"], "vehicle_id": command["vehicle_id"],
        "command_seq": command["seq"], "timestamp": timestamp, "seq": seq,
    }


def control_command(task, kind, desired):
    return {
        "protocol_version": "2.0", "type": "TASK_" + kind,
        **{name: task[name] for name in (
            "task_id", "vehicle_id", "map_id", "start", "destination", "background")},
        "timestamp": now_ms(), "seq": task["seq"] + 1, "desired": desired,
    }


def acknowledges(state, seq, status):
    return bool(state and state["command_seq"] == seq and state["status"] == status)


def matches_background_scene(task, frame):
    expects_sumo = task["background"].get("generation_mode") == "sumo"
    return expects_sumo == (frame.get("scene") in ("cosim", "sumo"))


def normalize_frame(kind, payload):
    if kind == "ego":
        motion = payload.get("motion")
        if not isinstance(motion, dict):
            raise ProtocolError("Missing motion")
        steering = motion.get("steering_angle")
        frame = {
            "position": point(payload.get("position")),
            "motion": {
                "speed": number(motion.get("speed"), "speed", 0),
                "heading": number(motion.get("heading"), "heading", 0, 360) % 360,
                "steering_angle": None if steering is None else number(steering, "steering_angle"),
            },
            "status": "RUNNING",
        }
        if payload.get("recorded_timestamp") is not None:
            frame["recorded_timestamp"] = integer(
                payload["recorded_timestamp"], "recorded_timestamp", 0, 2**63 - 1)
        if "link_latency" in payload:
            latency = payload["link_latency"]
            if not isinstance(latency, dict):
                raise ProtocolError("Invalid link latency")
            frame["link_latency"] = {
                key: number(latency[key], key, 0)
                for key in ("ego_publish_ms", "obstacle_receive_ms", "clock_probe_rtt_ms")
                if key in latency
            }
            if "obstacle_background_seq" in latency:
                frame["link_latency"]["obstacle_background_seq"] = integer(
                    latency["obstacle_background_seq"], "obstacle_background_seq", 1, 2**63 - 1)
        return frame

    if not isinstance(payload.get("vehicles"), list):
        raise ProtocolError("Missing background vehicles")
    vehicles = []
    ids = set()
    for vehicle in payload["vehicles"]:
        if not isinstance(vehicle, dict):
            raise ProtocolError("Invalid background vehicle")
        actor_id = vehicle.get("id")
        if type(actor_id) not in (int, str) or not str(actor_id) or actor_id in ids:
            raise ProtocolError("Invalid or repeated Actor ID")
        ids.add(actor_id)
        vehicle_type = vehicle.get("vehicle_type", "vehicle")
        if not isinstance(vehicle_type, str):
            raise ProtocolError("Invalid vehicle_type")
        state = {
            **point(vehicle), "id": actor_id, "vehicle_type": vehicle_type,
            "speed": number(vehicle.get("speed"), "speed", 0),
            "heading": number(vehicle.get("heading"), "heading", 0, 360) % 360,
            "length": number(vehicle.get("length"), "length", 0.001),
            "width": number(vehicle.get("width"), "width", 0.001),
        }
        for key in ("sumo_id", "route_id"):
            if key in vehicle:
                if not isinstance(vehicle[key], str) or not vehicle[key]:
                    raise ProtocolError(f"Invalid {key}")
                state[key] = vehicle[key]
        vehicles.append(state)
    frame = {"vehicles": vehicles}
    if "scene" in payload:
        scene = payload["scene"]
        if scene not in ("demo", "carla", "cosim", "sumo"):
            raise ProtocolError("Invalid background scene")
        frame["scene"] = scene
    for key in ("ego_seq", "ego_timestamp", "carla_received_timestamp", "sim_frame"):
        if payload.get(key) is not None:
            frame[key] = integer(payload[key], key, 0, 2**63 - 1)
    return frame


class Platform:
    ACTIONS = {
        "dispatch": ("WAITING", "DISPATCH", "ARMED"),
        "start": ("WAITING", "START", "RUNNING"),
        "pause": ("RUNNING", "PAUSE", "PAUSED"),
        "resume": ("PAUSED", "RESUME", "RUNNING"),
        "stop": (None, "STOP", "STOPPED"),
    }
    SOURCES = ("VEHICLE", "CARLA")
    TERMINAL = {"FAILED", "COMPLETED", "CANCELLED"}
    CHANNELS = {
        "control": "xpcontrolchannel", "status": "STATUSResult",
        "ego": "xpdatachannel", "background": "xpbackgroundchannel",
    }

    def __init__(self, store, vehicle_id, map_id, max_background=30, freshness_ms=2000,
                 history_limit=18000, channels=None, staged=False, background_mode=None):
        self.store = store
        self.vehicle_id = vehicle_id
        self.map_id = map_id
        self.max_background = max_background
        self.freshness_ms = freshness_ms
        self.history_limit = history_limit
        self.channels = {**self.CHANNELS, **(channels or {})}
        self.staged = staged
        self.background_mode = background_mode

    def create(self, payload, *, dispatch=False):
        if dispatch and not self.staged:
            raise Conflict("This server is not using staged tasks")
        if payload.get("vehicle_id") != self.vehicle_id or payload.get("map_id") != self.map_id:
            raise ProtocolError("Unknown vehicle or map")
        background = payload.get("background")
        if not isinstance(background, dict):
            raise ProtocolError("Expected background settings")
        generation_mode = background.get("generation_mode", self.background_mode)
        if "generation_mode" not in background and generation_mode is None:
            worker = self.devices()["CARLA"]
            generation_mode = "sumo" if worker["online"] and worker.get("mode") in ("cosim", "sumo") else "traffic_manager"
        if generation_mode not in ("traffic_manager", "sumo"):
            raise ProtocolError("Unknown background generation mode")
        if self.background_mode is not None and self.background_mode != generation_mode:
            raise ProtocolError(f"Test server is configured for {self.background_mode} background traffic")
        count = integer(background.get("vehicle_count"), "vehicle_count", 0, self.max_background)
        task_id = uuid4().hex
        task = {
            "task_id": task_id, "vehicle_id": self.vehicle_id, "map_id": self.map_id,
            "start": point(payload.get("start")), "destination": point(payload.get("destination")),
            "background": {"vehicle_count": count, "generation_mode": generation_mode},
            "desired": "WAITING", "seq": 0, "created_at": now_ms(),
        }
        key = task_key(task_id)
        if not dispatch:
            return self.store.atomic((key, "tasks"), lambda values: Update(
                task, {key: task, "tasks": [task_id, *(values["tasks"] or [])]},
            ))

        def submit(values):
            active = values["active"]
            if active and not active["released"]:
                raise Conflict("Simulation is assigned to another task")
            command = control_command(task, "DISPATCH", "ARMED")
            dispatched = {**task, "desired": "ARMED", "seq": command["seq"], "command": command}
            return Update(dispatched, {
                key: dispatched, "tasks": [task_id, *(values["tasks"] or [])],
                "active": {**command, "released": False},
            }, ((self.channels["control"], command),))

        return self.store.atomic((key, "tasks", "active"), submit)

    def tasks(self, limit=30):
        return [self.store.get(task_key(task_id))
                for task_id in (self.store.get("tasks") or [])[:limit]]

    def global_plan(self, task_id):
        key = task_key(task_id)
        if self.store.get(key) is None:
            raise Missing("Task does not exist")
        return self.store.get(key + ":global-plan")

    def save_global_plan(self, task_id, payload):
        if payload.get("vehicle_id") != self.vehicle_id:
            raise ProtocolError("Unknown vehicle")
        sequence = integer(payload.get("command_seq"), "command sequence", 1, 2**63 - 1)
        coordinates = payload.get("points")
        if not isinstance(coordinates, list) or not 2 <= len(coordinates) <= 5000:
            raise ProtocolError("Global plan must contain between 2 and 5000 points")
        points = [point(coordinate) for coordinate in coordinates]
        length = number(payload.get("length_m"), "global plan length", 0)
        key = task_key(task_id)
        plan_key = key + ":global-plan"

        def save(values):
            task = values[key]
            if task is None:
                raise Missing("Task does not exist")
            previous = values[plan_key]
            if previous:
                if previous["points"] == points and previous["length_m"] == length:
                    return Update(previous)
                raise Conflict("Task already has a global plan")
            active = values["active"]
            if (not self.matches(active, task) or active["released"] or task["seq"] != sequence
                    or task["desired"] not in ("ARMED", "RUNNING")):
                raise Conflict("Global plan does not match the active task revision")
            plan = {"task_id": task_id, "vehicle_id": self.vehicle_id, "map_id": task["map_id"],
                    "command_seq": sequence, "points": points, "length_m": length}
            return Update(plan, {plan_key: plan})

        return self.store.atomic((key, plan_key, "active"), save)

    def save_control_telemetry(self, task_id, payload):
        if payload.get("vehicle_id") != self.vehicle_id:
            raise ProtocolError("Unknown vehicle")
        sequence = integer(payload.get("command_seq"), "command sequence", 1, 2**63 - 1)
        timestamp = integer(payload.get("timestamp"), "timestamp", 0, 2**63 - 1)
        coordinates = payload.get("points")
        if not isinstance(coordinates, list) or len(coordinates) > 500:
            raise ProtocolError("Local trajectory must contain at most 500 points")
        sample = {"command_seq": sequence, "timestamp": timestamp,
                  "target_speed": number(payload.get("target_speed"), "target speed", 0),
                  "steering_angle": number(payload.get("steering_angle"), "steering angle"),
                  "points": [point(coordinate) for coordinate in coordinates]}
        key = task_key(task_id)
        telemetry_key = key + ":control-telemetry"

        def save(values):
            active = values["active"]
            if values[key] is None:
                raise Missing("Task does not exist")
            if (not active or active["task_id"] != task_id or active["seq"] != sequence
                    or active["released"] or active["desired"] != "RUNNING"):
                raise Conflict("Control telemetry does not match the running task revision")
            received = {**sample, "received_timestamp": now_ms()}
            prior = values[telemetry_key]
            if (not self.is_fresh(received) or (prior and prior["command_seq"] == sequence
                                               and prior["timestamp"] > timestamp)):
                raise Conflict("Control telemetry is stale")
            return Update(None, {telemetry_key: received})

        self.store.atomic((key, telemetry_key, "active"), save)

    def control_ready(self, task_id, vehicle_id, command_seq):
        if not self.staged:
            raise Conflict("This server is not using staged tasks")
        if vehicle_id != self.vehicle_id:
            raise ProtocolError("Unknown vehicle")
        sequence = integer(command_seq, "dispatch command sequence", 1, 2**63 - 1)
        return self.command(task_id, "start", ready_seq=sequence)

    def end_current(self, task_id):
        if not self.staged:
            raise Conflict("This server is not using staged tasks")
        return self.command(task_id, "stop", release_after_worker=True)

    def command(self, task_id, action, *, ready_seq=None, release_after_worker=False):
        if action not in self.ACTIONS:
            raise ProtocolError("Unknown action")
        required, kind, desired = self.ACTIONS[action]
        if action == "dispatch" and not self.staged:
            raise Conflict("This server is not using staged tasks")
        if action == "start" and self.staged:
            if ready_seq is None:
                raise Conflict("Wait for the control-ready signal")
            required = "ARMED"
        key = task_key(task_id)
        ego_key = key + ":ego"
        sources = tuple(key + ":" + source for source in self.SOURCES)

        def transition(values):
            task = values[key]
            active = values["active"]
            if task is None:
                raise Missing("Task does not exist")
            if release_after_worker and not self.matches(active, task):
                raise Conflict("The active task has changed")
            previous = task.get("command")
            if previous and previous["type"] == "TASK_" + kind:
                if ready_seq is not None and task.get("control_ready_seq") != ready_seq:
                    raise Conflict("The signal does not match the dispatched task")
                if release_after_worker and not active["released"] and not task.get("release_after_worker"):
                    cleaned = acknowledges(values[key + ":CARLA"], task["seq"], "CANCELLED")
                    return Update(previous, {
                        key: {**task, "release_after_worker": True},
                        "active": {**active, "release_after_worker": True, "released": cleaned},
                    })
                return Update(previous)
            if self.matches(active, task) and active["released"]:
                raise Conflict("Task already finished")
            if action in ("pause", "resume") and any(
                values[source] and values[source]["command_seq"] == task["seq"]
                and values[source]["status"] in self.TERMINAL for source in sources
            ):
                raise Conflict("Task is finishing or has failed")
            if required and task["desired"] != required:
                raise Conflict(f"Cannot {action} task in {task['desired']}")
            if ready_seq is not None:
                if ready_seq != task["seq"] or not self.matches(active, task):
                    raise Conflict("The signal does not match the dispatched task")
                ego = values[ego_key]
                if not self.is_fresh(ego) or ego["command_seq"] != ready_seq:
                    raise Conflict("Wait for a fresh ego position")
            if action == "stop" and task["desired"] == "WAITING":
                raise Conflict("Task has not started")
            if active and active["task_id"] != task_id and not (action in ("dispatch", "start") and active["released"]):
                raise Conflict("Simulation is assigned to another task")
            if action in ("dispatch", "start") and ready_seq is None and active and not active["released"]:
                raise Conflict("Waiting for the active task to finish")
            command = control_command(task, kind, desired)
            prestart_cancel = action == "stop" and task["desired"] == "ARMED"
            task = {**task, "desired": desired, "seq": command["seq"], "command": command}
            if prestart_cancel:
                task["cancelled_before_start"] = True
            if ready_seq is not None:
                task["control_ready_seq"] = ready_seq
                task["control_ready_at"] = command["timestamp"]
            next_active = {**command, "released": prestart_cancel}
            if release_after_worker:
                task["release_after_worker"] = next_active["release_after_worker"] = True
            return Update(command, {key: task, "active": next_active},
                          ((self.channels["control"], command),))

        return self.store.atomic((key, "active", ego_key, *sources), transition)

    def current(self):
        return self.store.get("active")

    def active_snapshot(self):
        command = self.current()
        return self.snapshot(command["task_id"]) if command and not command["released"] else None

    def agent_state(self, command, source):
        return self.for_revision(command, self.source(source))

    def for_revision(self, command, name):
        value = self.store.get(task_key(command["task_id"]) + ":" + name)
        return value if value and value["command_seq"] == command["seq"] else None

    def latest(self, command, kind):
        value = self.for_revision(command, kind)
        if not self.is_fresh(value):
            return None
        if kind == "background" and not matches_background_scene(command, value):
            return None
        return value

    def is_fresh(self, frame):
        if not frame:
            return False
        stamp = now_ms()
        return (abs(stamp - frame["timestamp"]) <= self.freshness_ms
                and abs(stamp - frame["received_timestamp"]) <= self.freshness_ms)

    def heartbeat(self, source, mode):
        source = self.source(source)
        key = "heartbeat:" + source
        value = {"source": source, "mode": mode, "vehicle_id": self.vehicle_id,
                 "hostname": gethostname(), "timestamp": now_ms()}
        self.store.atomic((key,), lambda _: Update(writes={key: value}))

    def source(self, source):
        if source not in self.SOURCES:
            raise ProtocolError("Unknown source")
        return source

    def devices(self):
        result = {}
        for source in self.SOURCES:
            info = self.store.get("heartbeat:" + source)
            result[source] = {
                **(info or {}), "online": bool(info and now_ms() - info["timestamp"] < 5000),
            }
        return result

    def status(self, command, source, status, message=""):
        source = self.source(source)
        if status not in ("RECEIVED", "READY", "RUNNING", "PAUSED", "FAILED",
                          "COMPLETED", "CANCELLED", "WAITING_DATA"):
            raise ProtocolError("Unknown task status")
        prefix = task_key(command["task_id"])
        keys = {name: prefix + ":" + name for name in self.SOURCES}

        def update(values):
            active = values["active"]
            if not self.matches(active, command):
                return Update(False)
            prior = values[keys[source]]
            if (prior and prior["command_seq"] == command["seq"]
                    and prior["status"] == status and prior["message"] == message):
                return Update(True)
            if active["released"] or (prior and prior["command_seq"] == command["seq"]
                                      and prior["status"] in self.TERMINAL):
                return Update(False)
            message_seq = (prior["seq"] + 1) if prior else 1
            state = {**envelope(command, "TASK_STATUS", message_seq, now_ms()),
                     "source": source, "status": status, "message": message}
            writes = {keys[source]: state}
            other = values[keys["VEHICLE" if source == "CARLA" else "CARLA"]]
            terminal = "CANCELLED" if active["desired"] == "STOPPED" else "COMPLETED"
            worker_finished = (source == "CARLA" and status == "CANCELLED"
                               and active.get("release_after_worker"))
            if worker_finished or (status == terminal and acknowledges(other, command["seq"], terminal)):
                writes["active"] = {**active, "released": True}
            return Update(True, writes, ((self.channels["status"], state),))

        return self.store.atomic(("active", *keys.values()), update)

    @staticmethod
    def matches(active, command):
        return bool(active and active["task_id"] == command["task_id"]
                    and active["seq"] == command["seq"])

    def frame(self, command, kind, payload):
        if kind not in ("ego", "background"):
            raise ProtocolError("Unknown frame type")
        timestamp = integer(payload.get("timestamp"), "timestamp", 0, 2**63 - 1)
        body = normalize_frame(kind, payload)
        key = task_key(command["task_id"]) + ":" + kind
        supplied_seq = payload.get("seq")

        def update(values):
            active = values["active"]
            if not self.matches(active, command) or active["released"]:
                return Update(False)
            if active["desired"] != "RUNNING" and not (active["desired"] == "ARMED" and kind == "ego"):
                return Update(False)
            if kind == "background" and not matches_background_scene(active, body):
                return Update(False)
            age = now_ms() - timestamp
            if age > self.freshness_ms or age < -self.freshness_ms:
                return Update(False)
            prior = values[key]
            next_seq = prior["seq"] + 1 if prior else 1
            seq = next_seq if supplied_seq is None else integer(supplied_seq, "seq", 1, 2**63 - 1)
            if seq < next_seq or (prior and prior["timestamp"] > timestamp):
                return Update(False)
            frame = {**envelope(command, "EGO_STATE" if kind == "ego" else "BACKGROUND_STATE",
                                seq, timestamp), **body, "received_timestamp": now_ms()}
            if kind == "background":
                frame["redis_publish_timestamp"] = self.store.clock_ms()
            return Update(frame, {key: frame}, ((self.channels[kind], frame),),
                          ((key + ":history", frame, self.history_limit),))

        return self.store.atomic(("active", key), update)

    def snapshot(self, task_id):
        key = task_key(task_id)
        keys = (key, *(key + ":" + item for item in (*self.SOURCES, "ego", "background", "control-telemetry")))

        def read(values):
            task = values[key]
            if task is None:
                raise Missing("Task does not exist")
            def current(name):
                value = values[key + ":" + name]
                return value if value and value["command_seq"] == task["seq"] else None

            agents = {source: current(source) for source in self.SOURCES}
            statuses = {value["status"] for value in agents.values() if value}
            desired = task["desired"]
            if desired == "STOPPED":
                worker_finished = task.get("release_after_worker") and acknowledges(
                    agents["CARLA"], task["seq"], "CANCELLED")
                cancelled = (task.get("cancelled_before_start") or worker_finished
                             or (all(agents.values()) and statuses == {"CANCELLED"}))
                status = "CANCELLED" if cancelled else "STOPPING"
            elif "FAILED" in statuses:
                status = "FAILED"
            elif "COMPLETED" in statuses:
                status = "COMPLETED" if all(agents.values()) and statuses == {"COMPLETED"} else "FINISHING"
            elif desired == "RUNNING":
                status = "RUNNING" if all(agents.values()) and statuses == {"RUNNING"} else "STARTING"
                if "WAITING_DATA" in statuses:
                    status = "WAITING_DATA"
            elif desired == "ARMED":
                status = "READY" if self.is_fresh(current("ego")) else "WAITING_EGO"
            else:
                status = desired

            ego = current("ego")
            if (desired not in ("ARMED", "RUNNING") or status in ("FINISHING", "COMPLETED")
                    or not self.is_fresh(ego)):
                ego = None
            background = current("background")
            conflict = None
            if not self.is_fresh(background) or desired != "RUNNING":
                background = None
            elif not matches_background_scene(task, background):
                conflict = background.get("scene", "unknown")
                background = None
            elif status not in ("STARTING", "RUNNING"):
                background = None
            telemetry = current("control-telemetry")
            if status not in ("STARTING", "RUNNING") or not self.is_fresh(telemetry):
                telemetry = None
            return Update({"task": task, "status": status, "agents": agents, "ego": ego,
                           "background": background, "background_conflict": conflict, "control_telemetry": telemetry})

        return self.store.atomic(keys, read)

    def history(self, task_id, limit):
        key = task_key(task_id)
        task = self.store.get(key)
        if task is None:
            raise Missing("Task does not exist")
        return {
            "ego": self.store.history(key + ":ego:history", limit),
            "background": [frame for frame in self.store.history(key + ":background:history", limit)
                           if matches_background_scene(task, frame)],
        }

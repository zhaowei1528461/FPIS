import logging
import math

from carla_scene import PoseOutsideMap
from platform_core import now_ms

LOG = logging.getLogger(__name__)


def interpolate(previous, current, at):
    if not previous or previous["timestamp"] >= current["timestamp"]:
        return current
    fraction = (at - previous["timestamp"]) / (current["timestamp"] - previous["timestamp"])
    fraction = max(0.0, min(1.0, fraction))
    position = dict(current["position"])
    for key in position.keys() & previous["position"].keys():
        start = previous["position"][key]
        position[key] = start + fraction * (position[key] - start)
    motion = dict(current["motion"])
    start_heading = previous["motion"]["heading"]
    delta = (motion["heading"] - start_heading + 180) % 360 - 180
    motion["heading"] = (start_heading + fraction * delta) % 360
    return {**current, "position": position, "motion": motion}


class DemoScene:
    mode = "demo"

    def __init__(self):
        self.count = 0
        self.frame = 0

    def open_task(self, command):
        self.count = command["background"]["vehicle_count"]

    def tick(self, ego):
        self.frame += 1
        position = ego["position"]
        heading = ego["motion"]["heading"]
        angle = math.radians(heading)
        return self.frame, [
            {"id": f"demo-{index + 1}", "speed": ego["motion"]["speed"], "heading": heading,
             "latitude": position["latitude"] + math.cos(angle) * (12 + index * 8) / 111_320,
             "longitude": position["longitude"] + math.sin(angle) * (12 + index * 8) /
             (111_320 * max(0.01, math.cos(math.radians(position["latitude"])))),
             "altitude": position.get("altitude", 0), "length": 4.5, "width": 1.8}
            for index in range(self.count)
        ]

    def close_task(self):
        self.count = 0

    def close(self):
        self.close_task()


class Worker:
    def __init__(self, platform, scene, tick_hz, publish_hz, interpolation_ms=50):
        self.platform = platform
        self.scene = scene
        self.interval = 1 / publish_hz
        self.tick_hz = tick_hz
        self.interpolation_ms = interpolation_ms
        self.identity = None
        self.open_task = None
        self.last_heartbeat = -math.inf
        self.next_publish = -math.inf
        self.last_status = None
        self.cleanup_error = None
        self.ego = self.previous_ego = None

    def report(self, command, status, message=""):
        if self.last_status != (status, message):
            self.platform.status(command, "CARLA", status, message)
            self.last_status = (status, message)

    def cleanup(self):
        if self.open_task is not None:
            try:
                self.scene.close_task()
            except RuntimeError as error:
                if self.cleanup_error != str(error):
                    LOG.warning("Retrying CARLA actor cleanup: %s", error)
                    self.cleanup_error = str(error)
                return False
            self.open_task = None
        self.cleanup_error = None
        return True

    def step(self, moment):
        if moment - self.last_heartbeat >= 1:
            self.platform.heartbeat("CARLA", self.scene.mode)
            self.last_heartbeat = moment
        command = self.platform.current()
        if not command:
            self.cleanup()
            return
        identity = command["task_id"], command["seq"]
        if self.identity != identity:
            if self.open_task != command["task_id"] or command["desired"] == "STOPPED":
                if not self.cleanup():
                    return
            self.identity = identity
            self.last_status = None
            self.ego = self.previous_ego = None
            self.next_publish = -math.inf
            previous = self.platform.agent_state(command, "CARLA")
            if previous and previous["status"] in self.platform.TERMINAL:
                self.last_status = (previous["status"], previous["message"])
            elif not command["released"]:
                self.report(command, "RECEIVED")
        if command["released"]:
            self.cleanup()
            return
        if command["desired"] == "STOPPED":
            self.report(command, "CANCELLED")
            return
        if command["desired"] == "PAUSED":
            self.report(command, "PAUSED")
            return
        if command["desired"] == "ARMED":
            if self.platform.latest(command, "ego"):
                self.report(command, "READY", "等待规控就绪")
            else:
                self.report(command, "WAITING_DATA", "等待上报自车位置")
            return
        if self.last_status and self.last_status[0] in ("FAILED", "COMPLETED"):
            self.cleanup()
            return

        vehicle = self.platform.agent_state(command, "VEHICLE")
        if vehicle and vehicle["status"] == "COMPLETED":
            if self.cleanup():
                self.report(command, "COMPLETED")
            return

        ego = self.platform.latest(command, "ego")
        if not ego:
            self.report(command, "WAITING_DATA", "Waiting for a fresh positioning sample")
            return
        if not self.ego or ego["seq"] != self.ego["seq"]:
            self.previous_ego, self.ego = self.ego, ego
            self.ego_arrival = now_ms()

        try:
            if self.open_task is None:
                sumo_requested = command["background"]["generation_mode"] == "sumo"
                if sumo_requested != (self.scene.mode in ("cosim", "sumo")):
                    raise ValueError("Task traffic source does not match the running Worker mode")
                self.open_task = command["task_id"]
                self.scene.open_task(command)
            pose = interpolate(self.previous_ego, ego, now_ms() - self.interpolation_ms)
            frame_number, actors = self.scene.tick(pose)
        except PoseOutsideMap as error:
            self.report(command, "WAITING_DATA", str(error))
            return
        except Exception as error:
            LOG.exception("Simulation step failed")
            self.cleanup()
            self.report(command, "FAILED", str(error))
            return

        target = command["background"]["vehicle_count"]
        count = len(actors)
        self.report(command, "RUNNING", f"Background vehicles {count}/{target}")
        if moment + 1e-7 >= self.next_publish:
            self.platform.frame(command, "background", {
                "timestamp": now_ms(), "ego_seq": ego["seq"], "ego_timestamp": ego["timestamp"],
                "carla_received_timestamp": self.ego_arrival, "sim_frame": frame_number,
                "scene": self.scene.mode, "vehicles": actors,
            })
            self.next_publish = moment + self.interval if self.next_publish == -math.inf else (
                self.next_publish + self.interval if moment - self.next_publish < self.interval
                else moment + self.interval)

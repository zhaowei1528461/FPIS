import csv
import json
import logging
import math
from bisect import bisect_right
from http.client import HTTPException
from pathlib import Path
from time import perf_counter_ns
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from platform_core import ProtocolError, now_ms, number, point

LOG = logging.getLogger(__name__)


def write_snapshot(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class Replay:
    mode = "csv"

    def __init__(self, path, yaw_offset=0, yaw_scale=-1):
        self.times, self.frames = [], []
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    timestamp = number(float(row["ros_time_sec"]), "recorded timestamp", 0)
                    position = point({"latitude": float(row["latitude"]), "longitude": float(row["longitude"])})
                    yaw = number(float(row["yaw"]), "source yaw")
                    # The replay export records vehicle speed in vx. Its vy
                    # values are inconsistent with the measured displacement.
                    speed = number(abs(float(row["vx"])), "speed", 0)
                    steering = row.get("steer_feedback")
                    steering = number(float(steering), "steering") if steering else None
                except (KeyError, TypeError, ValueError):
                    continue
                if self.times and timestamp <= self.times[-1]:
                    continue
                self.times.append(timestamp)
                self.frames.append({
                    "position": position,
                    "motion": {"speed": speed, "heading": (yaw_scale * math.degrees(yaw) + yaw_offset) % 360,
                               "steering_angle": steering},
                    "recorded_timestamp": round(timestamp * 1000),
                })
        if not self.times:
            raise ProtocolError(f"No valid GPS samples in {path}")
        self.origin = self.times[0]
        self.duration = self.times[-1] - self.origin

    def sample(self, elapsed):
        index = max(0, bisect_right(self.times, self.origin + elapsed) - 1)
        return {**self.frames[index], "timestamp": now_ms()}

    def finished(self, elapsed):
        return elapsed > self.duration


class LiveFile:
    mode = "live_file"

    def __init__(self, path):
        self.path = Path(path)

    def sample(self, elapsed):
        try:
            record = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(record, dict):
                point(record.get("position"))
                return record
        except (OSError, ValueError):
            return None
        return None

    def finished(self, elapsed):
        return False


class VehicleAgent:
    def __init__(self, platform, source, background_path=None, *, control_ready_api=None,
                 task_path=None, control_ready_path=None):
        self.platform = platform
        self.source = source
        self.background_path = Path(background_path) if background_path else None
        self.task_path = Path(task_path) if task_path else None
        self.control_ready_path = Path(control_ready_path) if control_ready_path else None
        self.task_state = None
        paths = [Path(path).resolve() for path in (self.background_path, self.task_path,
                 self.control_ready_path, getattr(source, "path", None)) if path is not None]
        if len(paths) != len(set(paths)):
            raise ValueError("Localization, obstacles, task and control-ready files must use different paths")
        self.identity = None
        self.task_id = None
        self.started = 0
        self.paused_at = None
        self.last_heartbeat = -math.inf
        self.last_status = None
        self.background = {"vehicles": []}
        self.written_background = False
        self.complete = False
        self.last_sample = None
        self.desired = None
        self.connected = False
        self.waiting = False
        self.last_position_log = -math.inf
        self.last_background_log = -math.inf
        self.control_ready_api = None
        self.next_control_ready = -math.inf
        self.last_publish_ms = None
        self.obstacle_latency = {}
        self.redis_clock = None
        self.next_clock_probe = -math.inf
        if control_ready_api is not None:
            url = urlsplit(control_ready_api)
            if url.scheme not in ("http", "https") or not url.hostname or url.query or url.fragment:
                raise ValueError("Control readiness requires an HTTP(S) Web base URL")
            if self.control_ready_path is None and source.mode != "csv":
                raise ValueError("Simulated control readiness requires a CSV source")
            self.control_ready_api = control_ready_api.rstrip("/")
        elif self.control_ready_path is not None:
            raise ValueError("A control-ready file requires the Web base URL")

    def report(self, command, status, message=""):
        if self.last_status != (status, message):
            accepted = self.platform.status(command, "VEHICLE", status, message)
            self.last_status = (status, message)
            note = {
                "READY": "自车定位已上报，等待规控就绪信号",
                "RUNNING": "虚实测试运行中，正在监听背景车",
                "WAITING_DATA": "等待有效自车位置",
                "PAUSED": "测试已暂停",
                "COMPLETED": "CSV 回放已完成，等待云端结束任务",
            }.get(status)
            if accepted and note:
                LOG.info("%s | 任务=%s", note, command["task_id"])

    def set_background(self, value):
        if value == self.background and (not self.background_path or self.written_background):
            return
        if self.background_path:
            write_snapshot(self.background_path, value)
            self.written_background = True
        self.background = value

    def set_task(self, command):
        if self.task_path is None:
            return
        value = {"active": False}
        if command and not command["released"]:
            value = {"active": True, "command_seq": command["seq"], **{
                key: command[key] for key in ("task_id", "vehicle_id", "map_id", "desired",
                                              "type", "start", "destination", "background")
            }}
        if value != self.task_state:
            write_snapshot(self.task_path, value)
            self.task_state = value

    def connection_lost(self):
        self.connected = False
        self.waiting = False
        self.redis_clock = None
        self.next_clock_probe = -math.inf
        self.last_publish_ms = None
        self.obstacle_latency = {}
        self.set_background({"vehicles": []})
        self.set_task(None)

    def wait_for_task(self):
        if not self.waiting:
            LOG.info("等待开始任务 | 车辆=%s", self.platform.vehicle_id)
            self.waiting = True

    def log_task(self, command):
        start, destination = command["start"], command["destination"]
        LOG.info(
            "收到测试任务 | 任务=%s | 版本=%s | 地图=%s | 起点=(%.8f, %.8f) | 终点=(%.8f, %.8f) | 背景车=%s",
            command["task_id"], command["seq"], command["map_id"],
            start["latitude"], start["longitude"], destination["latitude"], destination["longitude"],
            command["background"]["vehicle_count"],
        )

    def log_position(self, published, moment):
        if moment - self.last_position_log < 1:
            return
        position, motion = published["position"], published["motion"]
        LOG.info(
            "已上报自车位置 | 任务=%s | 序号=%s | 纬度=%.8f | 经度=%.8f | 速度=%.2f m/s | 航向=%.1f°",
            published["task_id"], published["seq"], position["latitude"], position["longitude"],
            motion["speed"], motion["heading"],
        )
        self.last_position_log = moment

    def log_background(self, frame, moment):
        if frame["seq"] == self.background.get("seq") or moment - self.last_background_log < 1:
            return
        vehicles = [
            "%s%s%s (%.8f, %.8f) %.2f m/s %.1f°" % (
                actor["id"], " / SUMO " + actor["sumo_id"] if actor.get("sumo_id") else "",
                " / 路线 " + actor["route_id"] if actor.get("route_id") else "",
                actor["latitude"], actor["longitude"], actor["speed"], actor["heading"],
            )
            for actor in frame["vehicles"]
        ]
        LOG.info("收到背景车信息 | 任务=%s | 序号=%s | 数量=%s | %s",
                 frame["task_id"], frame["seq"], len(vehicles), "；".join(vehicles) or "空场景")
        self.last_background_log = moment

    def measure_obstacle_delivery(self, frame, moment):
        received = perf_counter_ns()
        published = frame.get("redis_publish_timestamp")
        self.obstacle_latency = {}
        if published is None:
            return
        if moment >= self.next_clock_probe:
            sent = perf_counter_ns()
            redis_ms = self.platform.store.clock_ms()
            returned = perf_counter_ns()
            self.redis_clock = (redis_ms, (sent + returned) // 2, (returned - sent) / 1e6)
            self.next_clock_probe = moment + 5
        redis_ms, midpoint, rtt = self.redis_clock
        elapsed = redis_ms + (received - midpoint) / 1e6 - published
        if -rtt / 2 - 1 <= elapsed <= self.platform.freshness_ms + rtt / 2:
            self.obstacle_latency = {
                "obstacle_receive_ms": round(max(0, elapsed), 1),
                "obstacle_background_seq": frame["seq"],
                "clock_probe_rtt_ms": round(rtt, 1),
            }

    def read_background(self, command, moment):
        background = self.platform.latest(command, "background")
        if background is not None:
            if background["seq"] != self.background.get("seq"):
                self.measure_obstacle_delivery(background, moment)
            self.log_background(background, moment)
        else:
            self.obstacle_latency = {}
        self.set_background(background or {"task_id": self.task_id, "vehicle_id": command["vehicle_id"],
                                           "vehicles": []})

    def background_notice(self, moment):
        if not self.connected or self.desired != "RUNNING" or self.complete:
            return
        command = self.platform.current()
        if command and not command["released"] and self.identity == (command["task_id"], command["seq"]):
            self.read_background(command, moment)

    def send_control_ready(self, command, moment):
        if self.control_ready_api is None or self.last_sample is None or moment < self.next_control_ready:
            return
        note = "模拟规控就绪"
        if self.control_ready_path is not None:
            try:
                signal = json.loads(self.control_ready_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
            if (not isinstance(signal, dict) or signal.get("task_id") != command["task_id"]
                    or type(signal.get("command_seq")) is not int or signal["command_seq"] != command["seq"]):
                return
            note = "规控就绪"
        self.next_control_ready = moment + 2
        request = Request(
            f"{self.control_ready_api}/api/tasks/{command['task_id']}/control-ready",
            data=json.dumps({"vehicle_id": command["vehicle_id"], "command_seq": command["seq"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=1) as response:
                confirmation = json.load(response)
        except HTTPError as error:
            error.close()
            LOG.warning("%s请求返回 HTTP %s，稍后重试 | 任务=%s", note, error.code, command["task_id"])
            return
        except (OSError, HTTPException, ValueError) as error:
            LOG.warning("%s请求失败，稍后重试 | 任务=%s | %s", note, command["task_id"], error)
            return
        if (not isinstance(confirmation, dict) or confirmation.get("type") != "TASK_START"
                or confirmation.get("task_id") != command["task_id"]):
            LOG.warning("%s请求未收到当前任务的开始确认 | 任务=%s", note, command["task_id"])
            return
        self.next_control_ready = math.inf
        LOG.info("%s已获云端确认 | 任务=%s", note, command["task_id"])

    def step(self, moment):
        if moment - self.last_heartbeat >= 1:
            self.platform.heartbeat("VEHICLE", self.source.mode)
            self.last_heartbeat = moment
        command = self.platform.current()
        if command and (command["vehicle_id"], command["map_id"]) != (self.platform.vehicle_id, self.platform.map_id):
            command = None
        self.set_task(command)
        if not self.connected:
            LOG.info("已连接云端 Redis | 车辆=%s | 定位源=%s", self.platform.vehicle_id, self.source.mode)
            self.connected = True
        if not command:
            self.set_background({"vehicles": []})
            self.wait_for_task()
            return
        identity = command["task_id"], command["seq"]
        desired = command["desired"]
        if self.identity != identity:
            new_task = self.task_id != command["task_id"]
            if new_task or (self.desired == "ARMED" and desired == "RUNNING"):
                self.started = moment
                self.paused_at = None
                self.complete = False
            if desired == "PAUSED" and self.paused_at is None:
                self.paused_at = moment
            if desired == "RUNNING" and self.paused_at is not None:
                self.started += moment - self.paused_at
                self.paused_at = None
            self.last_status = None
            self.last_sample = None
            self.last_position_log = -math.inf
            self.last_background_log = -math.inf
            self.last_publish_ms = None
            self.obstacle_latency = {}
            self.next_control_ready = -math.inf
            if desired == "STOPPED" and (not new_task or not command["released"]):
                LOG.info("任务已结束 | 任务=%s", command["task_id"])
            elif not command["released"] and new_task:
                self.log_task(command)
            elif not command["released"] and desired == "RUNNING":
                LOG.info("收到%s指令 | 任务=%s",
                         "继续测试" if command["type"] == "TASK_RESUME" else "开始测试",
                         command["task_id"])
            self.task_id = command["task_id"]
            self.identity = identity
            self.desired = desired
            self.set_background({"task_id": self.task_id, "vehicle_id": command["vehicle_id"], "vehicles": []})
            previous = self.platform.agent_state(command, "VEHICLE")
            if previous and previous["status"] == "COMPLETED":
                self.complete = True
            elif not command["released"]:
                self.report(command, "RECEIVED")
        if command["released"]:
            self.wait_for_task()
            return
        self.waiting = False
        if desired == "STOPPED":
            self.report(command, "CANCELLED")
            return
        if desired == "PAUSED":
            self.report(command, "PAUSED")
            return
        if self.complete:
            return

        preview = desired == "ARMED"
        elapsed = 0 if preview else moment - self.started
        if not preview and self.source.finished(elapsed):
            self.report(command, "COMPLETED", "Replay finished")
            self.complete = True
            self.set_background({"task_id": self.task_id, "vehicle_id": command["vehicle_id"], "vehicles": []})
            return

        frame = self.source.sample(elapsed)
        accepted = False
        if frame is not None:
            stamp = frame.get("timestamp") if preview else frame.get("recorded_timestamp", frame.get("timestamp"))
            if stamp is not None and stamp != self.last_sample:
                try:
                    latency = dict(self.obstacle_latency)
                    if self.last_publish_ms is not None:
                        latency["ego_publish_ms"] = self.last_publish_ms
                    outgoing = {**frame, "link_latency": latency} if latency else frame
                    sent = perf_counter_ns()
                    accepted = self.platform.frame(command, "ego", outgoing)
                    elapsed_ms = (perf_counter_ns() - sent) / 1e6
                except ProtocolError as error:
                    LOG.warning("Discarded invalid ego frame: %s", error)
                else:
                    if accepted:
                        self.last_publish_ms = round(elapsed_ms, 1)
                        self.last_sample = stamp
                        self.log_position(accepted, moment)

        if accepted or self.platform.latest(command, "ego"):
            self.report(command, "READY" if preview else "RUNNING")
            if preview:
                self.send_control_ready(command, moment)
        else:
            self.report(command, "WAITING_DATA", "Waiting for a fresh positioning sample")
        if not preview:
            self.read_background(command, moment)

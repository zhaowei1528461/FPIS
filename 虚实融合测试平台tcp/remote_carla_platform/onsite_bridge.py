"""ROS2 adapters for the existing global planner and Python Onsite controller."""
import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from agent import write_snapshot
from carla_scene import MapProjection
from platform_core import integer, now_ms, number, point
from ros_input import read_global_info
from run_platform import read_config

EVALUATION_SCENARIOS = Path(__file__).with_name("frontend") / "evaluation_scenarios.json"


def map_yaw(heading, offset):
    return math.radians((270 - heading - offset) % 360 - 180)


def map_position(projection, position):
    gps = point(position)
    x, carla_y = projection.forward(gps["latitude"], gps["longitude"])
    return x, -carla_y


def read_ego(message, projection, speed_scale, heading_offset, length, width, ros_heading_offset=0):
    sample = read_global_info(message, speed_scale, ros_heading_offset)
    if sample is None:
        return None
    x, y = map_position(projection, sample["position"])
    body = message.linear_acceleration
    # The ROS lateral-speed signal is unreliable. Use zero body-frame lateral speed for planning.
    return sample["timestamp"], {
        "x": x, "y": y, "yaw": map_yaw(sample["motion"]["heading"], heading_offset),
        "vx": sample["motion"]["speed"], "vy": 0.0,
        "yaw_rate": number(body.y, "yaw rate"), "ax": number(body.z, "longitudinal acceleration"),
        "length": length, "width": width,
    }


def marker_fields(vehicle):
    gps = point(vehicle)
    return (gps["longitude"], gps["latitude"], number(vehicle["speed"], "speed", 0) * 3.6,
            number(vehicle["heading"], "heading", 0, 360),
            100 * number(vehicle["length"], "length", .001), 100 * number(vehicle["width"], "width", .001))


def obstacles_from_markers(markers, projection, heading_offset):
    obstacles = []
    for marker in markers:
        pose = marker.pose
        x, y = map_position(projection, {"latitude": pose.position.y, "longitude": pose.position.x})
        obstacles.append({"id": marker.id, "x": x, "y": y,
                          "yaw": map_yaw(number(pose.orientation.x, "heading", 0, 360), heading_offset),
                          "speed": number(pose.position.z, "speed", 0) / 3.6,
                          "length": number(marker.scale.x, "length", .1) / 100,
                          "width": number(marker.scale.y, "width", .1) / 100})
    return obstacles


def is_fresh(timestamp, stamp, age):
    return type(timestamp) is int and abs(stamp - timestamp) <= age


def task_key(task):
    return task["task_id"], task["command_seq"]


def frame_for_task(frame, task, stamp, age):
    return bool(task and task["desired"] == "RUNNING" and frame
                and frame.get("task_id") == task["task_id"] and frame.get("command_seq") == task["command_seq"]
                and frame.get("scene") in ("cosim", "sumo") and isinstance(frame.get("vehicles"), list)
                and type(frame.get("seq")) is int and is_fresh(frame.get("timestamp"), stamp, age))


def control_fields(decision, mode):
    stopped = decision.emergency or decision.no_solution or decision.goal
    return (0.0 if stopped else number(decision.steer_deg, "steer_deg"),
            0.0 if stopped else number(decision.target_speed, "target_speed", 0),
            number(decision.brake_bar, "brake_bar", 0), mode, 0.0)


def web_points(path, projection):
    points = []
    for node in path:
        latitude, longitude = projection.inverse(node["x"], -node["y"])
        points.append({"latitude": latitude, "longitude": longitude})
    return points


def post_task_data(web_url, task, endpoint, data, timeout):
    payload = {"vehicle_id": task["vehicle_id"], "command_seq": task["command_seq"], **data}
    url = f"{web_url.rstrip('/')}/api/tasks/{quote(task['task_id'], safe='')}/{endpoint}"
    request = Request(url, data=json.dumps(payload, allow_nan=False).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=timeout):
            pass
    except HTTPError as error:
        error.close()
        raise


def publish_web_plan(web_url, task, route, projection):
    post_task_data(web_url, task, "global-plan", {
        "points": web_points(route["points"], projection), "length_m": route["summary"]["length_m"],
    }, timeout=2)


def publish_control_telemetry(web_url, task, stamp, path, values, projection):
    post_task_data(web_url, task, "control-telemetry", {
        "timestamp": stamp, "points": web_points(path, projection),
        "steering_angle": values[0], "target_speed": values[1],
    }, timeout=.5)


class OnsiteSession:
    def __init__(self, planner, controller, projection, ego_type, obstacle_type, settings, route_presets=()):
        self.planner = planner
        self.controller = controller
        self.projection = projection
        self.ego_type = ego_type
        self.obstacle_type = obstacle_type
        self.settings = settings
        self.route_presets = route_presets
        self.task_id = None
        self.revision = None
        self.episode = 0
        self.route = None
        self.policy = None

    def map_position(self, position):
        return map_position(self.projection, position)

    def validate_route_entry(self, ego):
        _, _, _, reference = self.controller.reference.project(ego["x"], ego["y"], ego["yaw"])
        distance = math.hypot(ego["x"] - reference["x"], ego["y"] - reference["y"])
        limit = self.controller.config.max_tracking_error
        if distance > limit:
            raise ValueError(f"当前自车距匹配路径点 {distance:.1f} m，超出跟踪范围 {limit:.1f} m")
        heading_error = abs(math.remainder(ego["yaw"] - reference["yaw"], math.tau))
        if heading_error > math.pi / 2:
            raise ValueError("当前自车航向与匹配路径方向相差超过 90°")

    def prepare(self, task):
        if self.task_id == task["task_id"]:
            return False
        start = self.map_position(task["start"])
        goal = self.map_position(task["destination"])
        route_settings = {"vehicle_width": self.settings.get("ego_width", 1.8), **self.settings["route_settings"]}
        if task.get("map_id") == self.projection.map_name:
            for preset in self.route_presets:
                if task["start"] == preset["start"] and task["destination"] == preset["destination"]:
                    route_settings.update(preset.get("route_settings", {}))
                    break
        route = self.planner.plan({
            "start": {"x": start[0], "y": start[1]},
            "goal": {"x": goal[0], "y": goal[1]},
            "settings": route_settings,
        })
        self.episode += 1
        self.controller.reset(route, self.episode)
        self.route, self.task_id, self.revision = route, task["task_id"], None
        return True

    def control(self, task, ego, obstacles, dt):
        if task["desired"] != "RUNNING" or self.task_id != task["task_id"]:
            raise ValueError("控制需要当前任务的已准备路径")
        if self.revision != task["command_seq"]:
            self.controller.reset(self.route, self.episode)
            self.revision = task["command_seq"]
            if self.policy is not None:
                self.policy.reset()
        vehicle = self.ego_type(**ego)
        traffic = [self.obstacle_type(**ob) for ob in obstacles]
        if self.policy is None:
            return self.controller.step(vehicle, traffic, dt)
        speed = self.policy.target_speed(vehicle, traffic, self.controller.reference)
        decision = dict(episode_id=self.episode, step_id=self.controller.step_id, target_speed=speed)
        return self.controller.step(vehicle, traffic, dt, decision=decision)

    def zero_terminal_candidate_rejection(self, ego, station, lateral):
        """Replay the zero-terminal-speed, lane-centering candidate for diagnostics."""
        from python_onsite.trajectory import discretize, quartic, quintic

        vehicle = self.ego_type(**ego)
        reference = self.controller.reference
        config = self.controller.config
        origin = reference.at(station)
        heading_error = vehicle.yaw - origin["yaw"]
        cosine, sine = math.cos(heading_error), math.sin(heading_error)
        s_dot = (vehicle.vx * cosine - vehicle.vy * sine) / max(.1, 1 - origin["kappa"] * lateral)
        d_dot = vehicle.vx * sine + vehicle.vy * cosine
        longitudinal = quartic(station, max(0., s_dot), 0, 0, 0, config.horizon)
        lateral_profile = quintic(lateral, d_dot, 0, 0, 0, 0, config.horizon)
        initial = f"s_dot0={s_dot:+.3f} m/s，d_dot0={d_dot:+.3f} m/s"
        for sample in discretize(longitudinal, lateral_profile, config.horizon, config.trajectory_dt):
            lane_width = reference.at(sample.s)["lane_width"]
            left = lane_width * (vehicle.left_lanes + .5) - vehicle.width / 2 - config.lateral_margin
            right = -lane_width * (vehicle.right_lanes + .5) + vehicle.width / 2 + config.lateral_margin
            checks = (
                (sample.speed < -1e-6, "纵向速度为负"),
                (sample.acceleration > config.max_acceleration + 1e-6
                 or sample.acceleration < -config.max_deceleration - 1e-6, "纵向加速度超限"),
                (abs(sample.jerk) > config.max_jerk + 1e-6, "纵向加加速度超限"),
                (sample.s > reference.length + 1e-6, "超过路径终点"),
                (sample.d < right - 1e-6 or sample.d > left + 1e-6, "横向超出走廊"),
            )
            rejected = next((name for failed, name in checks if failed), None)
            if rejected is not None:
                return (f"{initial}，零终速候选首个违规={rejected}，t={sample.t:.2f} s，s={sample.s:.3f} m，"
                        f"d={sample.d:+.3f} m，走廊=[{right:+.3f}, {left:+.3f}] m，"
                        f"速度={sample.speed:.3f} m/s，加速度={sample.acceleration:+.3f} m/s²，"
                        f"加加速度={sample.jerk:+.3f} m/s³")
        return f"{initial}，零终速候选通过回放的可行性检查"


def start_planner(settings):
    sys.path.insert(0, str(Path(settings["planner_root"]).resolve()))
    from global_planner import GlobalPlanner
    from python_onsite import EgoState, Obstacle, OnsiteController, PlannerConfig

    xodr = settings["xodr"]
    projection = MapProjection(xodr, settings.get("offset_x", 0), settings.get("offset_y", 0),
                               settings.get("projection"))
    catalog = read_json(EVALUATION_SCENARIOS) or {}
    presets = catalog["scenarios"] if catalog.get("map_id") == projection.map_name else ()
    return OnsiteSession(GlobalPlanner(xodr), OnsiteController(PlannerConfig(**settings.get("controller", {}))),
                         projection, EgoState, Obstacle, settings, presets)


def read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def read_task(path, config):
    task = read_json(path)
    if (task and task.get("active") is True and task.get("vehicle_id") == config["vehicle_id"]
            and task.get("map_id") == config["map_id"] and isinstance(task.get("task_id"), str)
            and task["task_id"] and type(task.get("command_seq")) is int and task["command_seq"] > 0
            and task.get("desired") in ("ARMED", "RUNNING", "PAUSED", "STOPPED")):
        return task
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=Path(__file__).with_name("config.onsite.json"))
    args = parser.parse_args()
    run_bridge(Path(args.config), parser)


def run_bridge(path, parser, policy=None):
    path = path.resolve()
    config = read_config(path)
    settings = config["onsite"]
    for name in ("xodr", "planner_root"):
        settings[name] = str((path.parent / settings[name]).resolve())
    session = start_planner(settings)
    session.policy = policy
    agent = config["agent"]
    task_path = Path(agent["task_state"])
    ready_path = Path(agent["control_ready_file"])
    background_path = Path(agent["background_output"])
    web_url = agent["web_url"]
    if agent.get("source") != "ros2" or agent.get("simulate_control_ready") is not False:
        parser.error("Onsite requires agent.source=ros2 and agent.simulate_control_ready=false")
    live_output = settings.get("enable_vehicle_output", False)
    if type(live_output) is not bool:
        parser.error("onsite.enable_vehicle_output must be true or false")
    ctrl_topic = settings["vehicle_control_topic"] if live_output else settings["preview_control_topic"]
    if not live_output and ctrl_topic == settings["vehicle_control_topic"]:
        parser.error("Preview control topic must differ from the vehicle control topic")
    dt = 1 / number(settings["control_hz"], "control_hz", 1, 50)
    age = integer(settings["input_max_age_ms"], "input_max_age_ms", 100, config["freshness_ms"])
    offset = number(settings.get("heading_offset_deg", 0), "heading_offset_deg")
    mode = number(settings["control_mode"], "control_mode", 0)
    hold_brake = number(settings["hold_brake_bar"], "hold_brake_bar", 0)
    width = number(settings["ego_width"], "ego_width", .1)
    length = number(settings["ego_length"], "ego_length", .1)

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path as RosPath
    from rclpy.node import Node
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import Imu
    from visualization_msgs.msg import Marker, MarkerArray

    class Bridge(Node):
        def __init__(self):
            super().__init__("nanhu_onsite_planner")
            self.ego = None
            self.receipt = None
            self.pending_obstacles = None
            self.ready = None
            self.active_id = None
            self.last_notice = None
            self.last_plan_attempt = 0
            self.plan_upload = None
            self.uploaded_plan_id = None
            self.telemetry_upload = None
            self.next_telemetry_warning_at = 0
            self.next_upload_at = 0
            self.sent_control = False
            self.ctrl = self.create_publisher(Imu, ctrl_topic, 1)
            self.path = self.create_publisher(RosPath, settings["global_plan_topic"],
                                              QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL))
            topic = settings["obs_topic"]
            self.obs = self.create_publisher(MarkerArray, topic, 1)
            self.create_subscription(MarkerArray, topic, self.on_obstacles, 1)
            self.create_subscription(Imu, agent["ros_topic"], self.on_ego,
                                     QoSProfile(depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT))
            self.create_timer(dt, self.step)
            self.get_logger().info(f"已启动 Onsite 规控 | 障碍物 {topic} | 控制输出 {ctrl_topic}")

        def on_ego(self, message):
            try:
                self.ego = read_ego(message, session.projection, agent["ros_speed_scale"], offset, length, width,
                                    agent.get("ros_heading_offset_deg", 0))
            except (ValueError, TypeError):
                self.ego = None

        def on_obstacles(self, message):
            pending = self.pending_obstacles
            if pending is None:
                return
            key, _, stamp, count, namespace = pending
            if len(message.markers) != count or any(
                item.ns != namespace or item.header.stamp.sec * 1000 + item.header.stamp.nanosec // 1_000_000 != stamp
                for item in message.markers
            ):
                return
            try:
                self.receipt = key, stamp, obstacles_from_markers(message.markers, session.projection, offset)
            except ValueError:
                self.receipt = None

        def publish_obstacles(self, task, frame):
            key, seq, stamp = task_key(task), frame["seq"], frame["timestamp"]
            if self.pending_obstacles and self.pending_obstacles[:2] == (key, seq):
                return
            message = MarkerArray()
            namespace = f"nanhu/{key[0]}/{key[1]}"
            for vehicle in frame["vehicles"]:
                item = Marker()
                item.header.frame_id = "wgs84"
                item.header.stamp.sec, milliseconds = divmod(stamp, 1000)
                item.header.stamp.nanosec = milliseconds * 1_000_000
                item.ns = namespace
                item.id = integer(vehicle["id"], "CARLA actor id", 0, 2**31 - 1)
                item.type = Marker.CUBE
                item.action = Marker.ADD
                (item.pose.position.x, item.pose.position.y, item.pose.position.z,
                 item.pose.orientation.x, item.scale.x, item.scale.y) = marker_fields(vehicle)
                item.pose.orientation.w = 1.0
                item.scale.z = 1.5
                message.markers.append(item)
            self.pending_obstacles = key, seq, stamp, len(message.markers), namespace
            self.obs.publish(message)

        def publish_route(self, route):
            message = RosPath()
            message.header.frame_id = "map"
            message.header.stamp = self.get_clock().now().to_msg()
            for node in route["points"] if route else ():
                pose = PoseStamped()
                pose.header = message.header
                pose.pose.position.x, pose.pose.position.y = node["x"], node["y"]
                pose.pose.orientation.z = math.sin(node["yaw"] / 2)
                pose.pose.orientation.w = math.cos(node["yaw"] / 2)
                message.poses.append(pose)
            self.path.publish(message)

        def sync_web_plan(self, task, stamp):
            if self.plan_upload:
                task_id, future = self.plan_upload
                if not future.done():
                    return
                self.plan_upload = None
                try:
                    future.result()
                except (OSError, ValueError, RuntimeError) as error:
                    self.get_logger().warning(f"全局路径同步 Web 失败，将重试 | 任务={task_id} | {error}")
                else:
                    self.uploaded_plan_id = task_id
                    self.get_logger().info(f"全局路径已同步 Web | 任务={task_id}")
            if self.uploaded_plan_id != task["task_id"] and stamp >= self.next_upload_at:
                self.next_upload_at = stamp + 2000
                self.plan_upload = (task["task_id"], uploads.submit(
                    publish_web_plan, web_url, task, session.route, session.projection))

        def send_control(self, values):
            message = Imu()
            message.header.stamp = self.get_clock().now().to_msg()
            (message.orientation.x, message.orientation.y, message.orientation.z,
             message.orientation.w, message.linear_acceleration.x) = values
            self.ctrl.publish(message)

        def sync_control_telemetry(self, task, stamp, path, values):
            # Keep at most one upload pending so a slow Web service cannot queue old commands.
            if self.telemetry_upload is not None:
                if not self.telemetry_upload.done():
                    return
                try:
                    self.telemetry_upload.result()
                except (OSError, ValueError, RuntimeError) as error:
                    if stamp >= self.next_telemetry_warning_at:
                        self.get_logger().warning(f"局部规划数据同步 Web 失败 | {error}")
                        self.next_telemetry_warning_at = stamp + 2000
            self.telemetry_upload = uploads.submit(publish_control_telemetry, web_url, task, stamp,
                                                   path, values, session.projection)

        def log_notice(self, reason, details=""):
            if reason != self.last_notice:
                self.get_logger().info(f"{reason} | {details}" if details else reason)
                self.last_notice = reason

        def input_ages(self, stamp, frame):
            def frame_age(timestamp):
                return f"{stamp - timestamp} ms" if type(timestamp) is int else "无"

            return (f"定位帧龄={frame_age(self.ego[0] if self.ego else None)}，"
                    f"SUMO 帧龄={frame_age(frame.get('timestamp') if frame else None)}，"
                    f"障碍物回读帧龄={frame_age(self.receipt[1] if self.receipt else None)}，"
                    f"有效期={age} ms")

        def report_planner_stop(self, task, ego, result, obstacle_count, stamp, frame):
            reason = f"期望车速归零 | {result.reason}"
            if reason == self.last_notice:
                return
            reference = session.controller.reference.at(result.station)
            lateral_limit = reference["lane_width"] / 2 - width / 2 - session.controller.config.lateral_margin
            motion = (f"vx={ego['vx']:.3f} m/s，vy={ego['vy']:+.3f} m/s，"
                      f"航向差={math.degrees(math.remainder(ego['yaw'] - reference['yaw'], math.tau)):+.2f}°")
            if result.reason == "no_safe_trajectory" and result.candidates_feasible == 0:
                motion += " | " + session.zero_terminal_candidate_rejection(ego, result.station, result.lateral)
            self.log_notice(reason, (
                f"任务={task['task_id']}，版本={task['command_seq']}，"
                f"s={result.station:.3f} m，d={result.lateral:+.3f} m，参考线偏移限值={lateral_limit:.3f} m，"
                f"候选/可行/安全={result.candidates_all}/{result.candidates_feasible}/{result.candidates_safe}，"
                f"限速={result.speed_limit:.3f} m/s，障碍物={obstacle_count}，"
                f"规划耗时={result.planning_time_ms:.1f} ms | {motion} | {self.input_ages(stamp, frame)}"
            ))

        def hold(self, reason, running_task=None, *, frame=None):
            if session.policy is not None:
                # A discarded frame must not advance the next recurrent prediction.
                session.revision = None
            if self.sent_control:
                values = (0.0, 0.0, hold_brake, mode, 0.0)
                self.send_control(values)
                self.sent_control = running_task is not None
                if running_task is not None:
                    stamp = now_ms()
                    self.sync_control_telemetry(running_task, stamp, [], values)
                    self.log_notice(f"期望车速归零 | {reason}", self.input_ages(stamp, frame))
                    return
            self.log_notice(reason)

        def step(self):
            stamp = now_ms()
            task = read_task(task_path, config)
            key = task_key(task) if task else None
            task_id = key[0] if key else None
            if task_id != self.active_id:
                self.hold("切换任务" if task else "等待测试任务")
                self.publish_route(None)
                self.active_id = task_id
                self.ready = None
                self.last_plan_attempt = 0
                self.next_upload_at = 0

            active = bool(task and task["desired"] == "RUNNING")
            frame = read_json(background_path) if active else None
            compatible = frame_for_task(frame, task, stamp, age)
            if not compatible:
                if self.pending_obstacles is not None:
                    self.pending_obstacles = self.receipt = None
                    self.obs.publish(MarkerArray())
            if not task or task["desired"] not in ("ARMED", "RUNNING"):
                self.hold("等待测试任务或恢复")
                return
            try:
                if compatible:
                    self.publish_obstacles(task, frame)
                if session.task_id != task_id:
                    if stamp - self.last_plan_attempt < 1000:
                        return
                    self.last_plan_attempt = stamp
                    if session.prepare(task):
                        self.publish_route(session.route)
                        self.get_logger().info(f"全局路径已生成 | {session.route['summary']['length_m']:.1f} m")
                self.sync_web_plan(task, stamp)
                if self.ego is None or not is_fresh(self.ego[0], stamp, age):
                    self.hold("等待有效 /global_info", task if active else None, frame=frame)
                    return
                ego = self.ego[1]
                if not active or session.revision != task["command_seq"]:
                    session.validate_route_entry(ego)
                if not active:
                    current = read_task(task_path, config)
                    if (self.ready != key and current and current["desired"] == "ARMED"
                            and task_key(current) == key and is_fresh(self.ego[0], now_ms(), age)):
                        write_snapshot(ready_path, {"task_id": key[0], "command_seq": key[1]})
                        self.ready = key
                    self.hold("路径和定位已就绪，等待平台开始")
                    return
                if not self.receipt or self.receipt[0] != key or not is_fresh(self.receipt[1], stamp, age):
                    self.hold("等待当前任务的虚拟障碍物帧", task, frame=frame)
                    return
                result = session.control(task, ego, self.receipt[2], dt)
                current = read_task(task_path, config)
                if not current or current["desired"] != "RUNNING" or task_key(current) != key:
                    self.hold("任务状态已变化")
                    return
                new_time = now_ms()
                if not is_fresh(self.ego[0], new_time, age) or not is_fresh(self.receipt[1], new_time, age):
                    self.hold("规划输入已过期", task, frame=frame)
                    return
                values = control_fields(result, mode)
                self.send_control(values)
                self.sent_control = True
                path = [] if result.emergency or result.no_solution or result.goal else result.path
                self.sync_control_telemetry(current, new_time, path, values)
                if values[1] == 0:
                    self.report_planner_stop(current, ego, result, len(self.receipt[2]), new_time, frame)
                else:
                    self.last_notice = None
            except (ValueError, ArithmeticError, KeyError, OSError) as error:
                self.hold(f"Onsite 暂停输出行驶指令 | {error}", task if active else None, frame=frame)

    rclpy.init()
    with ThreadPoolExecutor(max_workers=1) as uploads:
        bridge = Bridge()
        try:
            rclpy.spin(bridge)
        except KeyboardInterrupt:
            pass
        finally:
            if rclpy.ok():
                bridge.hold("规控结束")
            bridge.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()

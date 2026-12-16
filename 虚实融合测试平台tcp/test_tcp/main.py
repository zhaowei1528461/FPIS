import json
import math
import os
import socket
import time

import carla
try:
    import cv2
except ModuleNotFoundError:
    cv2 = None
try:
    import numpy as np
except ModuleNotFoundError:
    np = None
from pyproj import Transformer
from config import SERVER
from leaderboard_score import (
    LeaderboardScorer,
    build_comfort_samples,
    format_score_report,
)

try:
    from agents.navigation.global_route_planner import GlobalRoutePlanner
except ModuleNotFoundError:
    GlobalRoutePlanner = None


CARLA_HOST = SERVER["carla"]["host"]
CARLA_PORT = SERVER["carla"]["port"]

XODR_PATH = SERVER["carla"]["xodr_path"]

TCP_HOST = SERVER["tcp"]["host"]
TCP_PORT = SERVER["tcp"]["port"]

ROS_BRIDGE_CONFIG = SERVER.get("ros2", {})
LOCAL_TO_CARLA = ROS_BRIDGE_CONFIG.get("local_to_carla", {})

PROJ_PARAMETER = SERVER["map_projection"]["proj_parameter"]
NET_OFFSET_X = SERVER["map_projection"]["net_offset_x"]
NET_OFFSET_Y = SERVER["map_projection"]["net_offset_y"]

EGO_BP_ID = SERVER["ego_vehicle"]["bp_id"]
EGO_Z = SERVER["ego_vehicle"]["z"]
YAW_OFFSET = SERVER["ego_vehicle"]["yaw_offset"]
EGO_ROUTE_CONFIG = SERVER.get("ego_route", {})
SENSORS_CONFIG = SERVER.get("sensors", {})

ROAD_ALIGNMENT_MODE = SERVER["road_alignment"]["mode"]
YAW_PROJECTION_MODE = SERVER["road_alignment"]["yaw_projection_mode"]
LANE_TRACKING_MODE = SERVER["road_alignment"]["lane_tracking_mode"]
MAX_YAW_STEP_DEG = SERVER["road_alignment"]["max_yaw_step_deg"]


# =========================
# 背景交通流配置
# =========================

TRAFFIC_CONFIG = SERVER["traffic"]
TRAFFIC_ENABLED = TRAFFIC_CONFIG["enabled"]
TRAFFIC_MODE = TRAFFIC_CONFIG["mode"]
TRAFFIC_MANAGER_PORT = TRAFFIC_CONFIG["traffic_manager_port"]
NPC_ROLE_NAME = TRAFFIC_CONFIG["npc_role_name"]

DYNAMIC_TRAFFIC_CONFIG = TRAFFIC_CONFIG["dynamic"]
TRAFFIC_RADIUS = DYNAMIC_TRAFFIC_CONFIG["radius"]
TRAFFIC_DESPAWN_RADIUS = DYNAMIC_TRAFFIC_CONFIG["despawn_radius"]
TRAFFIC_TARGET_COUNT = DYNAMIC_TRAFFIC_CONFIG["target_count"]
TRAFFIC_UPDATE_INTERVAL = DYNAMIC_TRAFFIC_CONFIG["update_interval"]
TRAFFIC_MIN_EGO_DISTANCE = DYNAMIC_TRAFFIC_CONFIG["min_ego_distance"]
NPC_AUTOPILOT = DYNAMIC_TRAFFIC_CONFIG["autopilot"]
NPC_SPEED_PERCENTAGE_DIFFERENCE = DYNAMIC_TRAFFIC_CONFIG["speed_percentage_difference"]
NPC_DISTANCE_TO_LEADING_VEHICLE = DYNAMIC_TRAFFIC_CONFIG["distance_to_leading_vehicle"]
SCRIPTED_TRAFFIC_CONFIG = TRAFFIC_CONFIG["scripted"]


transformer = Transformer.from_crs(
    "EPSG:4326",
    PROJ_PARAMETER,
    always_xy=True,
)

inverse_transformer = Transformer.from_crs(
    PROJ_PARAMETER,
    "EPSG:4326",
    always_xy=True,
)


tracking_state = {
    "waypoint": None,
    "target_yaw": None,
}

HEARTBEAT_TYPE = "heartbeat"
EGO_STATE_TYPE = "ego_state"
CONTROL_TYPE = "control"
START_COMMAND = "start"

collision_state = {
    "collided": False,
    "other_actor_id": None,
    "other_actor_type": None,
    "frame": None,
}

runtime_score_state = {
    "scorer": None,
    "start_time": None,
    "last_route_completion": None,
    "last_ego_speed_mps": 0.0,
    "history": [],
    "ego_motion_state": None,
    "other_vehicle_states": {},
    "ongoing_threat_events": {},
    "ongoing_interference_events": {},
    "recent_lane_change_time": -999.0,
    "recent_hard_brake_time": -999.0,
    "last_lane_key": None,
}

preview_state = {
    "front_camera_frame": None,
    "front_camera_window_name": "CARLA Front Camera",
    "front_camera_enabled": cv2 is not None and np is not None,
}

SCRIPTED_DRIVING_STYLE_CONFIGS = {
    "conservative": {
        "min_gap": 12.0,
        "time_headway": 2.4,
        "accel": 1.6,
        "brake": 4.0,
        "crawl_speed": 0.5,
    },
    "normal": {
        "min_gap": 8.0,
        "time_headway": 1.5,
        "accel": 2.4,
        "brake": 5.0,
        "crawl_speed": 0.8,
    },
    "aggressive": {
        "min_gap": 5.0,
        "time_headway": 0.9,
        "accel": 3.4,
        "brake": 6.2,
        "crawl_speed": 1.2,
    },
}


def serialize_actor_state(actor, speed_override=None):
    if not is_actor_alive(actor):
        return None

    transform = actor.get_transform()
    velocity = actor.get_velocity()
    lat, lon = carla_location_to_gps(transform.location)
    bounding_box = actor.bounding_box
    length = float(bounding_box.extent.x) * 2.0
    width = float(bounding_box.extent.y) * 2.0
    if speed_override is None:
        speed = math.sqrt(
            velocity.x * velocity.x
            + velocity.y * velocity.y
            + velocity.z * velocity.z
        )
    else:
        speed = float(speed_override)

    return {
        "id": actor.id,
        "lat": lat,
        "lon": lon,
        "x": transform.location.x,
        "y": transform.location.y,
        "z": transform.location.z,
        "yaw": transform.rotation.yaw,
        "heading_deg": transform.rotation.yaw,
        "speed": speed,
        "length": length,
        "width": width,
    }


def is_actor_alive(actor):
    if actor is None:
        return False

    try:
        return actor.is_alive
    except RuntimeError:
        return False
    except Exception:
        return False


def carla_location_to_gps(location):
    utm_x = float(location.x) - NET_OFFSET_X
    utm_y = float(-location.y) - NET_OFFSET_Y
    lon, lat = inverse_transformer.transform(utm_x, utm_y)
    return lat, lon


def load_xodr_map(client, xodr_path):
    if not os.path.exists(xodr_path):
        raise FileNotFoundError(f"XODR file not found: {xodr_path}")

    with open(xodr_path, "r", encoding="utf-8") as file:
        xodr_data = file.read()

    params = carla.OpendriveGenerationParameters(
        vertex_distance=2.0,
        max_road_length=500.0,
        wall_height=0.0,
        additional_width=0.6,
        smooth_junctions=True,
        enable_mesh_visibility=True,
    )

    print("[CARLA] 正在加载 OpenDRIVE 地图...")
    world = client.generate_opendrive_world(xodr_data, params)
    print("[CARLA] 地图加载完成")
    return world


def load_scripted_scenario():
    scenario_path = SCRIPTED_TRAFFIC_CONFIG.get("scenario_path", "")
    if not scenario_path:
        return {"vehicles": []}

    if not os.path.exists(scenario_path):
        print(f"[TRAFFIC] scripted scenario file not found: {scenario_path}")
        return {"vehicles": []}

    with open(scenario_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("scripted scenario file must contain a JSON object")

    vehicles = data.get("vehicles", [])
    if not isinstance(vehicles, list):
        raise ValueError("scripted scenario 'vehicles' must be a list")

    return {"vehicles": vehicles}


def gps_to_carla_transform(lat, lon, alt, yaw):
    utm_x, utm_y = transformer.transform(float(lon), float(lat))

    sumo_x = utm_x + NET_OFFSET_X
    sumo_y = utm_y + NET_OFFSET_Y

    input_yaw_deg = math.degrees(float(yaw))
    input_yaw_deg=input_yaw_deg+90
    carla_yaw = normalize_yaw_deg(-input_yaw_deg + YAW_OFFSET)

    transform = carla.Transform(
        carla.Location(
            x=float(sumo_x),
            y=float(-sumo_y),
            z=float(EGO_Z),
        ),
        carla.Rotation(
            pitch=0.0,
            yaw=carla_yaw,
            roll=0.0,
        ),
    )

    return transform, sumo_x, sumo_y


def local_global_info_to_carla_transform(x, y, yaw_rad):
    local = {
        "x": float(x),
        "y": float(y),
    }
    carla_x_source = str(LOCAL_TO_CARLA.get("x_from", "x")).lower()
    carla_y_source = str(LOCAL_TO_CARLA.get("y_from", "y")).lower()
    if carla_x_source not in local or carla_y_source not in local:
        raise ValueError(
            f"Unsupported local_to_carla axes: x_from={carla_x_source}, y_from={carla_y_source}"
        )

    carla_x = (
        local[carla_x_source] * float(LOCAL_TO_CARLA.get("x_scale", 1.0))
        + float(LOCAL_TO_CARLA.get("x_offset", 0.0))
    )
    carla_y = (
        local[carla_y_source] * float(LOCAL_TO_CARLA.get("y_scale", -1.0))
        + float(LOCAL_TO_CARLA.get("y_offset", 0.0))
    )

    return carla.Transform(
        carla.Location(
            x=carla_x,
            y=carla_y,
            z=float(EGO_Z),
        ),
        carla.Rotation(
            pitch=0.0,
            yaw=global_info_yaw_to_carla_yaw_deg(yaw_rad),
            roll=0.0,
        ),
    )


def global_info_yaw_to_carla_yaw_deg(yaw_rad):
    # /global_info uses the planner map frame; CARLA's y-axis is inverted here.
    return normalize_yaw_deg(
        math.degrees(float(yaw_rad)) * float(LOCAL_TO_CARLA.get("yaw_scale", -1.0))
        + float(LOCAL_TO_CARLA.get("yaw_offset_deg", 0.0))
    )


def carla_yaw_to_obs_heading_deg(carla_yaw_deg):
    # AutoDrive_onsite.cpp reads yaw as warpToPi((-orientation.x + 360) deg).
    return normalize_yaw_deg(float(carla_yaw_deg))


def get_ego_route_payload():
    start = EGO_ROUTE_CONFIG.get("start", {})
    end = EGO_ROUTE_CONFIG.get("end", {})

    def _normalize_point(point):
        return {
            "lat": float(point.get("lat", 0.0)),
            "lon": float(point.get("lon", 0.0)),
            "alt": float(point.get("alt", 0.0)),
            "yaw": float(point.get("yaw", 0.0)),
        }

    return {
        "start": _normalize_point(start),
        "end": _normalize_point(end),
    }



def spawn_ego_vehicle(world, transform):
    blueprint_library = world.get_blueprint_library()
    ego_bp = blueprint_library.find(EGO_BP_ID)
    ego_bp.set_attribute("role_name", "ego_vehicle")

    vehicle = world.try_spawn_actor(ego_bp, transform)

    if vehicle is None:
        print("[CARLA] 初始位置 spawn 失败，尝试抬高 z 后重新生成")
        transform.location.z += 1.0
        vehicle = world.try_spawn_actor(ego_bp, transform)

    if vehicle is None:
        raise RuntimeError("[CARLA] 自车生成失败，请检查坐标是否落在地图附近")

    vehicle.set_simulate_physics(False)
    print("[CARLA] 自车已生成")
    return vehicle


def reset_collision_state():
    collision_state["collided"] = False
    collision_state["other_actor_id"] = None
    collision_state["other_actor_type"] = None
    collision_state["frame"] = None


def reset_runtime_score_state():
    runtime_score_state["scorer"] = LeaderboardScorer()
    runtime_score_state["start_time"] = time.time()
    runtime_score_state["last_route_completion"] = None
    runtime_score_state["last_ego_speed_mps"] = 0.0
    runtime_score_state["history"] = []
    runtime_score_state["ego_motion_state"] = None
    runtime_score_state["other_vehicle_states"] = {}
    runtime_score_state["ongoing_threat_events"] = {}
    runtime_score_state["ongoing_interference_events"] = {}
    runtime_score_state["recent_lane_change_time"] = -999.0
    runtime_score_state["recent_hard_brake_time"] = -999.0
    runtime_score_state["last_lane_key"] = None


def update_runtime_score(on_road, route_completion=None):
    scorer = runtime_score_state["scorer"]
    if scorer is None:
        return

    if route_completion is not None:
        runtime_score_state["last_route_completion"] = route_completion

    scorer.update_route_progress(
        route_completion=route_completion,
        on_road=on_road,
    )


def append_runtime_history(speed=None, yaw_deg=None, route_completion=None):
    start_time = runtime_score_state["start_time"]
    if start_time is None:
        return
    if speed is None or yaw_deg is None:
        return

    timestamp = max(0.0, time.time() - start_time)
    history = runtime_score_state["history"]

    yaw_rate_deg_s = 0.0
    if history and yaw_deg is not None:
        previous = history[-1]
        previous_yaw = previous.get("yaw_deg")
        previous_time = previous.get("t")
        if previous_yaw is not None and previous_time is not None:
            dt = timestamp - previous_time
            if dt > 1e-6:
                yaw_delta = normalize_yaw_deg(float(yaw_deg) - float(previous_yaw))
                yaw_rate_deg_s = yaw_delta / dt

    history.append(
        {
            "t": timestamp,
            "speed_mps": float(speed),
            "yaw_deg": float(yaw_deg),
            "yaw_rate_deg_s": yaw_rate_deg_s,
            "route_completion": float(route_completion) if route_completion is not None else None,
        }
    )

    runtime_score_state["last_ego_speed_mps"] = float(speed)


def finalize_runtime_score(timed_out=False):
    scorer = runtime_score_state["scorer"]
    if scorer is None:
        return None

    return scorer.finalize(
        route_completion=runtime_score_state["last_route_completion"],
        timeout=timed_out,
        history=runtime_score_state["history"],
    )


def smallest_angle_diff_deg(angle_a, angle_b):
    diff = abs(float(angle_a) - float(angle_b)) % 360.0
    return min(diff, 360.0 - diff)


def build_velocity_vector_from_speed_yaw(speed_mps, yaw_deg):
    yaw_rad = math.radians(float(yaw_deg))
    return carla.Vector3D(
        x=float(speed_mps) * math.cos(yaw_rad),
        y=float(speed_mps) * math.sin(yaw_rad),
        z=0.0,
    )


def estimate_motion_state(previous_state, location, now):
    if previous_state is None:
        return {
            "location": carla.Location(location.x, location.y, location.z),
            "time": now,
            "velocity": carla.Vector3D(0.0, 0.0, 0.0),
        }

    dt = now - previous_state["time"]
    if dt <= 1e-5:
        return {
            "location": carla.Location(location.x, location.y, location.z),
            "time": now,
            "velocity": previous_state["velocity"],
        }

    velocity = carla.Vector3D(
        x=(location.x - previous_state["location"].x) / dt,
        y=(location.y - previous_state["location"].y) / dt,
        z=(location.z - previous_state["location"].z) / dt,
    )
    return {
        "location": carla.Location(location.x, location.y, location.z),
        "time": now,
        "velocity": velocity,
    }


def _pass_same_lane_same_direction_ahead(world, ego_location, ego_transform, actor_location, actor_transform):
    ego_wp = world.get_map().get_waypoint(
        ego_location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    other_wp = world.get_map().get_waypoint(
        actor_location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    if ego_wp is None or other_wp is None:
        return False, {}

    if ego_wp.road_id != other_wp.road_id or ego_wp.lane_id != other_wp.lane_id:
        return False, {"ego_wp": ego_wp, "other_wp": other_wp}

    yaw_diff = smallest_angle_diff_deg(
        ego_transform.rotation.yaw,
        actor_transform.rotation.yaw,
    )
    if yaw_diff > 10.0:
        return False, {"ego_wp": ego_wp, "other_wp": other_wp, "yaw_diff": yaw_diff}

    ego_yaw_rad = math.radians(ego_transform.rotation.yaw)
    cos_yaw = math.cos(ego_yaw_rad)
    sin_yaw = math.sin(ego_yaw_rad)
    rel_pos = actor_location - ego_location
    x_rel = rel_pos.x * cos_yaw + rel_pos.y * sin_yaw
    if x_rel <= 0.0:
        return False, {
            "ego_wp": ego_wp,
            "other_wp": other_wp,
            "yaw_diff": yaw_diff,
            "x_rel": x_rel,
            "cos_yaw": cos_yaw,
            "sin_yaw": sin_yaw,
        }

    return True, {
        "ego_wp": ego_wp,
        "other_wp": other_wp,
        "yaw_diff": yaw_diff,
        "x_rel": x_rel,
        "cos_yaw": cos_yaw,
        "sin_yaw": sin_yaw,
    }


def detect_ttc_and_cooperativeness(ego_vehicle, background_traffic_manager):
    scorer = runtime_score_state["scorer"]
    if scorer is None or ego_vehicle is None or background_traffic_manager is None:
        return

    if not is_actor_alive(ego_vehicle):
        return

    now = time.time()
    world = background_traffic_manager.world
    ego_transform = ego_vehicle.get_transform()
    ego_location = ego_transform.location
    ego_speed = float(runtime_score_state.get("last_ego_speed_mps", 0.0))
    ego_velocity = build_velocity_vector_from_speed_yaw(
        ego_speed,
        ego_transform.rotation.yaw,
    )
    ego_waypoint = world.get_map().get_waypoint(
        ego_location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    if ego_waypoint is not None:
        lane_key = (ego_waypoint.road_id, ego_waypoint.lane_id)
        last_lane_key = runtime_score_state["last_lane_key"]
        if last_lane_key is not None and last_lane_key != lane_key:
            runtime_score_state["recent_lane_change_time"] = now
        runtime_score_state["last_lane_key"] = lane_key

    if ego_vehicle.get_acceleration().x < -0.6 * 9.81:
        runtime_score_state["recent_hard_brake_time"] = now

    ego_forward_vector = ego_transform.get_forward_vector()
    current_tet_actor_ids = set()
    current_frame_nearby_speeds = []
    active_interference_in_frame = {}

    for vehicle in background_traffic_manager.get_managed_vehicles():
        if vehicle.id == ego_vehicle.id or not is_actor_alive(vehicle):
            continue

        other_transform = vehicle.get_transform()
        other_location = other_transform.location
        distance = ego_location.distance(other_location)

        previous_motion_state = runtime_score_state["other_vehicle_states"].get(vehicle.id)
        current_motion_state = estimate_motion_state(
            previous_motion_state,
            other_location,
            now,
        )
        other_velocity = current_motion_state["velocity"]
        other_speed = math.sqrt(
            other_velocity.x * other_velocity.x
            + other_velocity.y * other_velocity.y
            + other_velocity.z * other_velocity.z
        )

        if previous_motion_state is not None:
            delta_t = now - previous_motion_state["time"]
            if delta_t > 1e-5:
                previous_velocity = previous_motion_state["velocity"]
                accel_vector = (other_velocity - previous_velocity) / delta_t
                deceleration = -accel_vector.dot(other_transform.get_forward_vector())
                if 6.0 <= deceleration < 10.0:
                    is_caused_by_ego = (
                        (now - runtime_score_state["recent_lane_change_time"]) < 2.0
                        or (now - runtime_score_state["recent_hard_brake_time"]) < 2.0
                    )
                    rel_vec = other_location - ego_location
                    is_behind = (
                        ego_forward_vector.dot(rel_vec) < 0
                        and rel_vec.length() < 15.0
                    )
                    if is_caused_by_ego and is_behind:
                        active_interference_in_frame[vehicle.id] = True
                        if vehicle.id not in runtime_score_state["ongoing_interference_events"]:
                            scorer.record_infraction(
                                "interfering_driving_events",
                                f"Interfering driving event with actor {vehicle.id}",
                                metadata={
                                    "actor_id": vehicle.id,
                                    "distance": round(distance, 6),
                                    "timestamp": round(now, 6),
                                    "actor_type": vehicle.type_id,
                                },
                            )
                            runtime_score_state["ongoing_interference_events"][vehicle.id] = now

        runtime_score_state["other_vehicle_states"][vehicle.id] = current_motion_state

        if distance <= 10.0:
            yaw_diff = smallest_angle_diff_deg(
                ego_transform.rotation.yaw,
                other_transform.rotation.yaw,
            )
            if yaw_diff <= 10.0:
                current_frame_nearby_speeds.append(other_speed)

        if distance <= 10.0:
            ego_yaw_rad = math.radians(ego_transform.rotation.yaw)
            cos_yaw = math.cos(ego_yaw_rad)
            sin_yaw = math.sin(ego_yaw_rad)
            rel_pos = other_location - ego_location
            x_rel = rel_pos.x * cos_yaw + rel_pos.y * sin_yaw

            relative_vel = other_velocity - ego_velocity
            vx_rel = relative_vel.x * cos_yaw + relative_vel.y * sin_yaw
            ttc_lon = -x_rel / (vx_rel + 1e-8) if vx_rel < -0.1 else math.inf
            if 0.0 < ttc_lon < 2.0:
                current_tet_actor_ids.add(vehicle.id)
                if vehicle.id not in runtime_score_state["ongoing_threat_events"]:
                    scorer.record_infraction(
                        "ttc_violations",
                        f"TTC violation with actor {vehicle.id}: ttc={ttc_lon:.3f}s",
                        metadata={
                            "timestamp": round(now, 6),
                            "actor_id": vehicle.id,
                            "ttc": round(ttc_lon, 6),
                            "distance": round(distance, 6),
                            "actor_type": vehicle.type_id,
                            "x_rel": round(x_rel, 6),
                            "vx_rel": round(vx_rel, 6),
                        },
                    )
                    runtime_score_state["ongoing_threat_events"][vehicle.id] = {
                        "start_time": now
                    }

    ended_threat_ids = set(runtime_score_state["ongoing_threat_events"].keys()) - current_tet_actor_ids
    for actor_id in ended_threat_ids:
        event_data = runtime_score_state["ongoing_threat_events"].pop(actor_id)
        duration = now - event_data["start_time"]
        if duration >= 1.0:
            scorer.record_infraction(
                "low_speed_obstruction_events",
                f"TET event with actor {actor_id}: duration={duration:.3f}s",
                metadata={
                    "actor_id": actor_id,
                    "duration": round(duration, 6),
                    "timestamp": round(now, 6),
                },
            )

    cooled_down_interference_ids = []
    for actor_id, start_time in runtime_score_state["ongoing_interference_events"].items():
        if actor_id not in active_interference_in_frame and now > start_time + 5.0:
            cooled_down_interference_ids.append(actor_id)
    for actor_id in cooled_down_interference_ids:
        del runtime_score_state["ongoing_interference_events"][actor_id]


def build_score_visualization_payload(score_result):
    history = runtime_score_state.get("history", [])
    return {
        "status": score_result["status"],
        "score_route": score_result["score_route"],
        "score_penalty": score_result["score_penalty"],
        "score_composed": score_result["score_composed"],
        "num_infractions": score_result["num_infractions"],
        "details": score_result.get("details", {}),
        "event_log": score_result.get("event_log", []),
        "infractions": {
            key: len(value)
            for key, value in score_result["infractions"].items()
            if len(value) > 0
        },
        "history": history,
    }


def save_score_visualization(score_result):
    payload = build_score_visualization_payload(score_result)
    output_dir = os.path.join(os.getcwd(), "artifacts")
    os.makedirs(output_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    png_path = os.path.join(output_dir, f"leaderboard_score_{timestamp}.png")
    comfort_png_path = os.path.join(output_dir, f"leaderboard_comfort_{timestamp}.png")
    json_path = os.path.join(output_dir, f"leaderboard_score_{timestamp}.json")

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        try:
            import seaborn as sns

            sns.set_theme(style="whitegrid")
        except Exception:
            plt.style.use("default")
        windows_font_dir = os.path.join(
            os.environ.get("WINDIR", r"C:\Windows"),
            "Fonts",
        )
        chinese_font_candidates = [
            os.environ.get("LEADERBOARD_CHINESE_FONT"),
            os.environ.get("MATPLOTLIB_CHINESE_FONT"),
            os.path.join(windows_font_dir, "simhei.ttf"),
            os.path.join(windows_font_dir, "msyh.ttf"),
            os.path.join(windows_font_dir, "msyh.ttc"),
            os.path.join(windows_font_dir, "simsun.ttc"),
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.otf",
            "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJKsc-Regular.otf",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/arphic/uming.ttc",
            "/usr/share/fonts/truetype/arphic/ukai.ttc",
        ]
        chinese_font_path = next(
            (
                font_path
                for font_path in chinese_font_candidates
                if font_path and os.path.exists(font_path)
            ),
            None,
        )
        cn_font = None
        if chinese_font_path:
            font_manager.fontManager.addfont(chinese_font_path)
            cn_font = font_manager.FontProperties(fname=chinese_font_path)
            cn_font_name = cn_font.get_name()
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [
                cn_font_name,
                "SimHei",
                "Microsoft YaHei",
                "SimSun",
                "DejaVu Sans",
            ]
            print(
                "[LEADERBOARD SCORE] chinese font loaded: "
                f"{chinese_font_path} ({cn_font_name})"
            )
        else:
            print(
                "[LEADERBOARD SCORE] chinese font not found; "
                "Chinese labels may render as boxes. "
                "Install fonts-noto-cjk or set LEADERBOARD_CHINESE_FONT."
            )
        plt.rcParams["axes.unicode_minus"] = False
    except Exception as exc:
        print(f"[LEADERBOARD SCORE] visualization skipped: {exc}")
        print(f"[LEADERBOARD SCORE] raw data saved to {json_path}")
        return

    details = payload.get("details", {})
    safety_details = details.get("safety", {})
    compliance_details = details.get("compliance", {})
    efficiency_details = details.get("efficiency", {})
    cooperativeness_details = details.get("cooperativeness", {})
    comfort_details = details.get("comfort", {})
    infraction_counts = payload["infractions"]

    def get_infraction_count(*keys):
        return sum(int(infraction_counts.get(key, 0)) for key in keys)

    def set_title(ax, text):
        ax.set_title(text, fontproperties=cn_font)

    def set_xlabel(ax, text):
        ax.set_xlabel(text, fontproperties=cn_font)

    def set_ylabel(ax, text):
        ax.set_ylabel(text, fontproperties=cn_font)

    def apply_tick_font(ax):
        if cn_font is None:
            return
        for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
            tick_label.set_fontproperties(cn_font)

    text_total_score = "\u603b\u5f97\u5206"
    text_score = "\u5206\u6570"
    text_count = "\u6b21\u6570"
    text_infraction_count = "\u8fdd\u89c4\u6b21\u6570"
    text_dimension_score = "\u5404\u7ef4\u5ea6\u5f97\u5206"
    text_violation_duration = "\u6a2a\u7eb5\u5411\u8fdd\u89c4\u65f6\u957f"
    text_duration_sec = "\u65f6\u957f (s)"
    text_comfort_report = "\u8212\u9002\u6027\u6307\u6807\u8d8b\u52bf"
    text_time_sec = "\u65f6\u95f4 (s)"
    text_metric_value = "\u6307\u6807\u503c"
    text_threshold = "\u9608\u503c"
    text_violation = "\u8fdd\u89c4"
    text_speed = "\u901f\u5ea6"
    text_speed_mps = "\u901f\u5ea6 (m/s)"

    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    fig.suptitle("Leaderboard Session Report", fontsize=18, fontproperties=cn_font)

    ax1 = axes[0, 0]
    total_score = float(payload["score_composed"])
    bars = ax1.bar([0], [total_score], color=["#2f7d32"])
    ax1.set_xticks([0], [text_total_score], fontproperties=cn_font)
    ax1.set_ylim(0, 105)
    set_title(ax1, f"{text_total_score} ({payload['status']})")
    set_ylabel(ax1, text_score)
    for bar in bars:
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            total_score + 1.0,
            f"{total_score:.2f}",
            ha="center",
            va="bottom",
        )
    apply_tick_font(ax1)

    ax2 = axes[0, 1]
    infraction_labels = [
        "\u78b0\u649e",
        "\u4f4e\u901f\u963b\u585e",
        "\u8f66\u9053\u4fb5\u5165",
        "\u95ef\u7ea2\u706f",
        "\u5e72\u6270\u9a7e\u9a76",
        "TTC\u65f6\u95f4\u78b0\u649e",
    ]
    infraction_values = [
        get_infraction_count(
            "collisions_pedestrian",
            "collisions_vehicle",
            "collisions_layout",
        ),
        get_infraction_count("low_speed_obstruction_events", "vehicle_blocked"),
        get_infraction_count("lane_invasion_events", "outside_route_lanes"),
        get_infraction_count("red_light_violations"),
        get_infraction_count("interfering_driving_events"),
        get_infraction_count("ttc_violations"),
    ]
    infraction_positions = list(range(len(infraction_labels)))
    bars = ax2.barh(infraction_positions, infraction_values, color="#6d4c41")
    ax2.set_yticks(
        infraction_positions,
        infraction_labels,
        fontproperties=cn_font,
    )
    set_title(ax2, text_infraction_count)
    set_xlabel(ax2, text_count)
    ax2.set_xlim(0, max(1.0, max(infraction_values, default=0) * 1.2))
    for bar, value in zip(bars, infraction_values):
        ax2.text(value + 0.03, bar.get_y() + bar.get_height() / 2.0, str(value), va="center")
    apply_tick_font(ax2)

    ax3 = axes[1, 0]
    dimension_labels = [
        "\u5b89\u5168\u6027",
        "\u5408\u89c4\u6027",
        "\u6548\u7387\u6027",
        "\u8212\u9002\u6027",
        "\u534f\u4f5c\u6027",
    ]
    dimension_values = [
        safety_details.get("score", 0.0),
        compliance_details.get("score", 0.0),
        efficiency_details.get("score", 0.0),
        comfort_details.get("score", 0.0),
        cooperativeness_details.get("score", 0.0),
    ]
    dimension_positions = list(range(len(dimension_labels)))
    bars = ax3.barh(dimension_positions, dimension_values, color="#1565c0")
    ax3.set_yticks(
        dimension_positions,
        dimension_labels,
        fontproperties=cn_font,
    )
    set_title(ax3, text_dimension_score)
    set_xlabel(ax3, text_score)
    ax3.set_xlim(0, 105)
    for bar, value in zip(bars, dimension_values):
        ax3.text(value + 0.5, bar.get_y() + bar.get_height() / 2.0, f"{float(value):.2f}", va="center")
    apply_tick_font(ax3)

    ax4 = axes[1, 1]
    violation_durations = comfort_details.get("violation_durations", {})
    comfort_labels = [
        "\u7eb5\u5411\u52a0\u901f\u5ea6\u8fdd\u89c4\u65f6\u957f",
        "\u6a2a\u5411\u52a0\u901f\u5ea6\u8fdd\u89c4\u65f6\u957f",
        "\u7eb5\u5411\u52a0\u52a0\u901f\u5ea6\u8fdd\u89c4\u65f6\u957f",
        "\u6a2a\u5411\u52a0\u52a0\u901f\u5ea6\u8fdd\u89c4\u65f6\u957f",
    ]
    comfort_values = [
        float(violation_durations.get("ax", 0.0)),
        float(violation_durations.get("ay", 0.0)),
        float(violation_durations.get("jx", 0.0)),
        float(violation_durations.get("jy", 0.0)),
    ]
    comfort_positions = list(range(len(comfort_labels)))
    bars = ax4.barh(comfort_positions, comfort_values, color="#00897b")
    ax4.set_yticks(
        comfort_positions,
        comfort_labels,
        fontproperties=cn_font,
    )
    set_title(ax4, text_violation_duration)
    set_xlabel(ax4, text_duration_sec)
    ax4.set_xlim(0, max(1.0, max(comfort_values, default=0.0) * 1.2))
    for bar, value in zip(bars, comfort_values):
        ax4.text(value + 0.03, bar.get_y() + bar.get_height() / 2.0, f"{value:.2f}", va="center")
    apply_tick_font(ax4)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"[LEADERBOARD SCORE] visualization saved to {png_path}")
    print(f"[LEADERBOARD SCORE] visualization data saved to {json_path}")

    comfort_samples = build_comfort_samples(payload.get("history", []))
    fig_comfort, comfort_axes = plt.subplots(2, 2, figsize=(18, 10))
    fig_comfort.suptitle(text_comfort_report, fontsize=18, fontproperties=cn_font)

    thresholds = comfort_details.get("thresholds", {})
    comfort_metric_specs = [
        (
            "ax",
            "\u7eb5\u5411\u52a0\u901f\u5ea6 ax",
            "#2f7d32",
            float(thresholds.get("ax", 3.0)),
        ),
        (
            "ay",
            "\u6a2a\u5411\u52a0\u901f\u5ea6 ay",
            "#1565c0",
            float(thresholds.get("ay", 0.5)),
        ),
        (
            "jx",
            "\u7eb5\u5411\u52a0\u52a0\u901f\u5ea6 jx",
            "#ef6c00",
            float(thresholds.get("jx", 6.0)),
        ),
        (
            "jy",
            "\u6a2a\u5411\u52a0\u52a0\u901f\u5ea6 jy",
            "#6d4c41",
            float(thresholds.get("jy", 1.0)),
        ),
    ]

    sample_times = [sample["t"] for sample in comfort_samples]
    for ax, (metric, label, color, threshold) in zip(
        comfort_axes.ravel(),
        comfort_metric_specs[:2],
    ):
        values = [
            (
                math.nan
                if sample.get(metric) is None
                else float(sample.get(metric))
            )
            for sample in comfort_samples
        ]
        violation_times = [
            sample["t"]
            for sample in comfort_samples
            if sample.get(metric) is not None
            and abs(float(sample[metric])) > threshold
        ]
        violation_values = [
            float(sample[metric])
            for sample in comfort_samples
            if sample.get(metric) is not None
            and abs(float(sample[metric])) > threshold
        ]

        if sample_times:
            ax.plot(sample_times, values, color=color, linewidth=1.8, label=label)
            ax.axhline(
                threshold,
                color="#c62828",
                linestyle="--",
                linewidth=1.2,
                label=f"+{text_threshold}",
            )
            ax.axhline(
                -threshold,
                color="#c62828",
                linestyle="--",
                linewidth=1.2,
                label=f"-{text_threshold}",
            )
            if violation_times:
                ax.scatter(
                    violation_times,
                    violation_values,
                    color="#c62828",
                    s=16,
                    label=text_violation,
                    zorder=3,
                )
        else:
            ax.text(
                0.5,
                0.5,
                "No runtime history",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

        set_title(ax, label)
        set_xlabel(ax, text_time_sec)
        set_ylabel(ax, text_metric_value)
        apply_tick_font(ax)
        legend_kwargs = {"loc": "upper right"}
        if cn_font is not None:
            legend_kwargs["prop"] = cn_font
        legend = ax.legend(**legend_kwargs)
        if legend is not None and cn_font is not None:
            for text in legend.get_texts():
                text.set_fontproperties(cn_font)

    ax_jerk = comfort_axes.ravel()[2]
    has_jerk_values = False
    for metric, label, color, threshold in comfort_metric_specs[2:]:
        values = [
            (
                math.nan
                if sample.get(metric) is None
                else float(sample.get(metric))
            )
            for sample in comfort_samples
        ]
        violation_times = [
            sample["t"]
            for sample in comfort_samples
            if sample.get(metric) is not None
            and abs(float(sample[metric])) > threshold
        ]
        violation_values = [
            float(sample[metric])
            for sample in comfort_samples
            if sample.get(metric) is not None
            and abs(float(sample[metric])) > threshold
        ]

        if sample_times:
            ax_jerk.plot(
                sample_times,
                values,
                color=color,
                linewidth=1.8,
                label=label,
            )
            ax_jerk.axhline(
                threshold,
                color=color,
                linestyle="--",
                linewidth=1.0,
                alpha=0.55,
            )
            ax_jerk.axhline(
                -threshold,
                color=color,
                linestyle="--",
                linewidth=1.0,
                alpha=0.55,
            )
            if violation_times:
                ax_jerk.scatter(
                    violation_times,
                    violation_values,
                    color="#c62828",
                    s=16,
                    label=f"{label} {text_violation}",
                    zorder=3,
                )
            has_jerk_values = has_jerk_values or any(
                sample.get(metric) is not None for sample in comfort_samples
            )

    if sample_times:
        ax_jerk.text(
            0.02,
            0.04,
            "warm-up ignored",
            ha="left",
            va="bottom",
            transform=ax_jerk.transAxes,
            fontsize=9,
        )
        if not has_jerk_values:
            ax_jerk.text(
                0.5,
                0.5,
                "No jerk samples",
                ha="center",
                va="center",
                transform=ax_jerk.transAxes,
            )
    else:
        ax_jerk.text(
            0.5,
            0.5,
            "No runtime history",
            ha="center",
            va="center",
            transform=ax_jerk.transAxes,
        )
    set_title(ax_jerk, "\u52a0\u52a0\u901f\u5ea6 jx / jy")
    set_xlabel(ax_jerk, text_time_sec)
    set_ylabel(ax_jerk, text_metric_value)
    apply_tick_font(ax_jerk)
    legend_kwargs = {"loc": "upper right"}
    if cn_font is not None:
        legend_kwargs["prop"] = cn_font
    legend = ax_jerk.legend(**legend_kwargs)
    if legend is not None and cn_font is not None:
        for text in legend.get_texts():
            text.set_fontproperties(cn_font)

    speed_history = [
        sample
        for sample in payload.get("history", [])
        if sample.get("t") is not None and sample.get("speed_mps") is not None
    ]
    speed_times = [float(sample["t"]) for sample in speed_history]
    speed_values = [float(sample["speed_mps"]) for sample in speed_history]
    ax_speed = comfort_axes.ravel()[3]
    if speed_times:
        ax_speed.plot(
            speed_times,
            speed_values,
            color="#455a64",
            linewidth=1.8,
            label=text_speed,
        )
        ax_speed.set_ylim(0.0, max(1.0, max(speed_values) * 1.15))
    else:
        ax_speed.text(
            0.5,
            0.5,
            "No speed history",
            ha="center",
            va="center",
            transform=ax_speed.transAxes,
        )
    set_title(ax_speed, text_speed)
    set_xlabel(ax_speed, text_time_sec)
    set_ylabel(ax_speed, text_speed_mps)
    apply_tick_font(ax_speed)
    legend_kwargs = {"loc": "upper right"}
    if cn_font is not None:
        legend_kwargs["prop"] = cn_font
    legend = ax_speed.legend(**legend_kwargs)
    if legend is not None and cn_font is not None:
        for text in legend.get_texts():
            text.set_fontproperties(cn_font)

    fig_comfort.tight_layout(rect=[0, 0, 1, 0.96])
    fig_comfort.savefig(comfort_png_path, dpi=180, bbox_inches="tight")
    plt.close(fig_comfort)

    print(f"[LEADERBOARD SCORE] comfort visualization saved to {comfort_png_path}")


def attach_collision_sensor(world, ego_vehicle):
    blueprint_library = world.get_blueprint_library()
    collision_bp = blueprint_library.find("sensor.other.collision")

    sensor = world.spawn_actor(
        collision_bp,
        carla.Transform(),
        attach_to=ego_vehicle,
    )

    def _on_collision(event):
        other_actor = getattr(event, "other_actor", None)
        collision_state["collided"] = True
        collision_state["frame"] = getattr(event, "frame", None)
        collision_state["other_actor_id"] = getattr(other_actor, "id", None)
        collision_state["other_actor_type"] = getattr(other_actor, "type_id", None)

        print("[COLLISION] 自车发生碰撞")
        print(f"[COLLISION] frame={collision_state['frame']}")
        print(f"[COLLISION] other_actor_id={collision_state['other_actor_id']}")
        print(f"[COLLISION] other_actor_type={collision_state['other_actor_type']}")
        if runtime_score_state["scorer"] is not None:
            runtime_score_state["scorer"].record_collision(
                collision_state["other_actor_type"] or "",
                message=(
                    "Collision from CARLA sensor with "
                    f"{collision_state['other_actor_type'] or 'unknown actor'}"
                ),
                actor_id=collision_state["other_actor_id"],
                distance=0.0,
                timestamp=time.time(),
            )

    sensor.listen(_on_collision)
    print("[COLLISION] 自车碰撞传感器已挂载")
    return sensor


def _build_sensor_transform(transform_config):
    transform_config = transform_config or {}
    return carla.Transform(
        carla.Location(
            x=float(transform_config.get("x", 0.0)),
            y=float(transform_config.get("y", 0.0)),
            z=float(transform_config.get("z", 0.0)),
        ),
        carla.Rotation(
            pitch=float(transform_config.get("pitch", 0.0)),
            yaw=float(transform_config.get("yaw", 0.0)),
            roll=float(transform_config.get("roll", 0.0)),
        ),
    )


def _apply_sensor_attributes(blueprint, attributes):
    for key, value in (attributes or {}).items():
        if blueprint.has_attribute(str(key)):
            blueprint.set_attribute(str(key), str(value))


def attach_configured_sensors(world, ego_vehicle):
    blueprint_library = world.get_blueprint_library()
    attached_sensors = []

    lidar_config = SENSORS_CONFIG.get("lidar", {})
    if lidar_config.get("enabled", False):
        lidar_bp = blueprint_library.find(
            lidar_config.get("bp_id", "sensor.lidar.ray_cast")
        )
        _apply_sensor_attributes(lidar_bp, lidar_config.get("attributes", {}))
        lidar_transform = _build_sensor_transform(lidar_config.get("transform", {}))
        lidar_sensor = world.spawn_actor(
            lidar_bp,
            lidar_transform,
            attach_to=ego_vehicle,
        )
        attached_sensors.append(
            {
                "name": "lidar",
                "type": "lidar",
                "actor": lidar_sensor,
            }
        )
        print("[SENSOR] lidar attached")

    camera_config = SENSORS_CONFIG.get("cameras", {})
    if camera_config.get("enabled", False):
        camera_bp_id = camera_config.get("bp_id", "sensor.camera.rgb")
        camera_attributes = camera_config.get("attributes", {})
        for view_config in camera_config.get("views", []):
            camera_bp = blueprint_library.find(camera_bp_id)
            _apply_sensor_attributes(camera_bp, camera_attributes)
            view_name = str(view_config.get("name", "camera"))
            camera_transform = _build_sensor_transform(
                view_config.get("transform", {})
            )
            camera_sensor = world.spawn_actor(
                camera_bp,
                camera_transform,
                attach_to=ego_vehicle,
            )
            attached_sensors.append(
                {
                    "name": view_name,
                    "type": "camera",
                    "actor": camera_sensor,
                }
            )
            print(f"[SENSOR] camera attached: {view_name}")

    return attached_sensors


def destroy_attached_sensors(attached_sensors):
    for sensor_info in attached_sensors:
        sensor_actor = sensor_info.get("actor")
        if not is_actor_alive(sensor_actor):
            continue

        try:
            sensor_actor.stop()
        except Exception:
            pass

        try:
            sensor_actor.destroy()
            print(f"[SENSOR] destroyed: {sensor_info.get('name', 'unknown')}")
        except RuntimeError:
            pass
        except Exception as exc:
            print(
                f"[SENSOR] destroy failed for {sensor_info.get('name', 'unknown')}: {exc}"
            )


def _on_front_camera_image(image):
    if not preview_state["front_camera_enabled"]:
        return

    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))
    preview_state["front_camera_frame"] = array[:, :, :3]


def enable_front_camera_preview(attached_sensors):
    if not preview_state["front_camera_enabled"]:
        if cv2 is None or np is None:
            print("[SENSOR] front camera preview disabled: cv2/numpy unavailable")
        return

    for sensor_info in attached_sensors:
        if sensor_info.get("type") != "camera":
            continue
        if sensor_info.get("name") != "front":
            continue

        sensor_actor = sensor_info.get("actor")
        if not is_actor_alive(sensor_actor):
            return

        sensor_actor.listen(_on_front_camera_image)
        print("[SENSOR] front camera preview enabled")
        return


def render_front_camera_preview():
    if not preview_state["front_camera_enabled"]:
        return

    frame = preview_state.get("front_camera_frame")
    if frame is None:
        return

    cv2.imshow(
        preview_state["front_camera_window_name"],
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
    )
    cv2.waitKey(1)


def close_front_camera_preview():
    if not preview_state["front_camera_enabled"]:
        return

    try:
        cv2.destroyWindow(preview_state["front_camera_window_name"])
    except Exception:
        pass


def follow_ego_with_spectator(world, transform):
    spectator = world.get_spectator()
    spectator_transform = carla.Transform(
        carla.Location(
            x=transform.location.x,
            y=transform.location.y,
            z=transform.location.z + 50.0,
        ),
        carla.Rotation(
            pitch=-90.0,
            yaw=0.0,
            roll=0.0,
        ),
    )
    spectator.set_transform(spectator_transform)


def snap_transform_to_road(world, raw_transform):
    waypoint = world.get_map().get_waypoint(
        raw_transform.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )

    if waypoint is None:
        print("[CARLA] 未找到附近道路 waypoint，使用原始位置")
        return raw_transform

    return carla.Transform(
        carla.Location(
            x=waypoint.transform.location.x,
            y=waypoint.transform.location.y,
            z=waypoint.transform.location.z + 0.5,
        ),
        carla.Rotation(
            pitch=0.0,
            yaw=waypoint.transform.rotation.yaw,
            roll=0.0,
        ),
    )


def normalize_yaw_deg(yaw):
    while yaw > 180.0:
        yaw -= 360.0
    while yaw <= -180.0:
        yaw += 360.0
    return yaw


def clamp_yaw_step(previous_yaw, target_yaw, max_step_deg):
    if previous_yaw is None:
        return normalize_yaw_deg(target_yaw)

    delta = normalize_yaw_deg(target_yaw - previous_yaw)

    if delta > max_step_deg:
        delta = max_step_deg
    elif delta < -max_step_deg:
        delta = -max_step_deg

    return normalize_yaw_deg(previous_yaw + delta)


def choose_best_waypoint_from_previous(previous_waypoint, raw_location):
    candidate_waypoints = [previous_waypoint]

    next_waypoints = previous_waypoint.next(3.0)
    if next_waypoints:
        candidate_waypoints.extend(next_waypoints)

    previous_candidates = previous_waypoint.previous(3.0)
    if previous_candidates:
        candidate_waypoints.extend(previous_candidates)

    best_waypoint = None
    best_distance = None

    for candidate in candidate_waypoints:
        dx = raw_location.x - candidate.transform.location.x
        dy = raw_location.y - candidate.transform.location.y
        distance = math.hypot(dx, dy)

        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_waypoint = candidate

    return best_waypoint


def get_tracking_waypoint(world, raw_transform):
    direct_waypoint = world.get_map().get_waypoint(
        raw_transform.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )

    if LANE_TRACKING_MODE != "continuous":
        tracking_state["waypoint"] = direct_waypoint
        return direct_waypoint

    previous_waypoint = tracking_state["waypoint"]

    if previous_waypoint is None:
        tracking_state["waypoint"] = direct_waypoint
        return direct_waypoint

    tracked_waypoint = choose_best_waypoint_from_previous(
        previous_waypoint,
        raw_transform.location,
    )

    if direct_waypoint is None:
        tracking_state["waypoint"] = tracked_waypoint
        return tracked_waypoint

    if tracked_waypoint is None:
        tracking_state["waypoint"] = direct_waypoint
        return direct_waypoint

    direct_distance = math.hypot(
        raw_transform.location.x - direct_waypoint.transform.location.x,
        raw_transform.location.y - direct_waypoint.transform.location.y,
    )

    tracked_distance = math.hypot(
        raw_transform.location.x - tracked_waypoint.transform.location.x,
        raw_transform.location.y - tracked_waypoint.transform.location.y,
    )

    selected_waypoint = (
        tracked_waypoint
        if tracked_distance <= direct_distance + 1.5
        else direct_waypoint
    )

    tracking_state["waypoint"] = selected_waypoint
    return selected_waypoint


def choose_projected_yaw(raw_transform, lane_transform):
    lane_yaw = normalize_yaw_deg(lane_transform.rotation.yaw)
    raw_yaw = normalize_yaw_deg(raw_transform.rotation.yaw)

    if YAW_PROJECTION_MODE == "lane_tangent":
        target_yaw = lane_yaw
    elif YAW_PROJECTION_MODE == "recorded_path":
        yaw_diff = normalize_yaw_deg(raw_yaw - lane_yaw)
        target_yaw = lane_yaw if abs(yaw_diff) <= 90.0 else normalize_yaw_deg(lane_yaw + 180.0)
    elif YAW_PROJECTION_MODE == "raw":
        target_yaw = raw_yaw
    else:
        raise ValueError(f"Unsupported YAW_PROJECTION_MODE: {YAW_PROJECTION_MODE}")

    target_yaw = clamp_yaw_step(
        tracking_state["target_yaw"],
        target_yaw,
        MAX_YAW_STEP_DEG,
    )

    tracking_state["target_yaw"] = target_yaw
    return target_yaw


def project_to_lane_centerline(world, raw_transform):
    waypoint = get_tracking_waypoint(world, raw_transform)

    if waypoint is None:
        tracking_state["waypoint"] = None
        tracking_state["target_yaw"] = normalize_yaw_deg(raw_transform.rotation.yaw)
        return raw_transform

    lane_transform = waypoint.transform
    lane_yaw_rad = math.radians(lane_transform.rotation.yaw)

    forward_x = math.cos(lane_yaw_rad)
    forward_y = math.sin(lane_yaw_rad)

    dx = raw_transform.location.x - lane_transform.location.x
    dy = raw_transform.location.y - lane_transform.location.y

    longitudinal = dx * forward_x + dy * forward_y

    projected_x = lane_transform.location.x + longitudinal * forward_x
    projected_y = lane_transform.location.y + longitudinal * forward_y

    projected_yaw = choose_projected_yaw(raw_transform, lane_transform)

    return carla.Transform(
        carla.Location(
            x=projected_x,
            y=projected_y,
            z=lane_transform.location.z + 0.5,
        ),
        carla.Rotation(
            pitch=0.0,
            yaw=projected_yaw,
            roll=0.0,
        ),
    )


def measure_distance_to_road_center(world, raw_transform):
    waypoint = world.get_map().get_waypoint(
        raw_transform.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )

    if waypoint is None:
        return None, None

    dx = raw_transform.location.x - waypoint.transform.location.x
    dy = raw_transform.location.y - waypoint.transform.location.y

    distance = math.hypot(dx, dy)
    return waypoint.transform, distance


def choose_target_transform(world, raw_transform):
    if ROAD_ALIGNMENT_MODE == "raw":
        return raw_transform

    snapped_transform = snap_transform_to_road(world, raw_transform)

    if ROAD_ALIGNMENT_MODE == "full":
        return snapped_transform

    if ROAD_ALIGNMENT_MODE == "height_only":
        return carla.Transform(
            carla.Location(
                x=raw_transform.location.x,
                y=raw_transform.location.y,
                z=snapped_transform.location.z,
            ),
            carla.Rotation(
                pitch=raw_transform.rotation.pitch,
                yaw=raw_transform.rotation.yaw,
                roll=raw_transform.rotation.roll,
            ),
        )

    if ROAD_ALIGNMENT_MODE == "centerline_projection":
        return project_to_lane_centerline(world, raw_transform)

    raise ValueError(f"Unsupported ROAD_ALIGNMENT_MODE: {ROAD_ALIGNMENT_MODE}")


def get_actor_bounding_radius(actor):
    bounding_box = actor.bounding_box
    extent = bounding_box.extent
    return math.sqrt(
        float(extent.x) * float(extent.x)
        + float(extent.y) * float(extent.y)
        + float(extent.z) * float(extent.z)
    )


def actors_overlap(actor_a, actor_b):
    if not is_actor_alive(actor_a) or not is_actor_alive(actor_b):
        return False

    try:
        transform_a = actor_a.get_transform()
        transform_b = actor_b.get_transform()
    except RuntimeError:
        return False
    except Exception:
        return False

    center_distance = transform_a.location.distance(transform_b.location)
    radius_sum = get_actor_bounding_radius(actor_a) + get_actor_bounding_radius(actor_b)
    if center_distance > radius_sum:
        return False

    bbox_a = actor_a.bounding_box
    bbox_b = actor_b.bounding_box

    for vertex in bbox_a.get_world_vertices(transform_a):
        if bbox_b.contains(vertex, transform_b):
            return True

    for vertex in bbox_b.get_world_vertices(transform_b):
        if bbox_a.contains(vertex, transform_a):
            return True

    return False


def detect_background_collision(ego_vehicle, background_traffic_manager):
    if ego_vehicle is None or background_traffic_manager is None:
        return None

    for vehicle in background_traffic_manager.get_managed_vehicles():
        if vehicle.id == ego_vehicle.id:
            continue

        if actors_overlap(ego_vehicle, vehicle):
            return vehicle

    return None


# =========================
# 动态背景交通流模块
# =========================

class BaseTrafficManager:
    def update(self):
        return None

    def destroy_all(self):
        return None

    def get_snapshot(self):
        return []

    def get_managed_vehicles(self):
        return []


class DynamicTrafficManager(BaseTrafficManager):
    def __init__(self, world, ego_vehicle):
        self.world = world
        self.ego_vehicle = ego_vehicle
        self.map = world.get_map()

        self.vehicle_ids = []
        self.last_update_time = 0.0
        self.spawn_cursor = 0

        self.blueprint_library = world.get_blueprint_library()
        self.vehicle_bps = self._load_vehicle_blueprints()

        client = carla.Client(CARLA_HOST, CARLA_PORT)
        client.set_timeout(5.0)

        self.traffic_manager = client.get_trafficmanager(TRAFFIC_MANAGER_PORT)
        self.traffic_manager.set_global_distance_to_leading_vehicle(
            NPC_DISTANCE_TO_LEADING_VEHICLE
        )
        self.traffic_manager.set_synchronous_mode(False)

        print("[TRAFFIC] dynamic traffic manager started")

    def _get_managed_vehicles(self):
        if not self.vehicle_ids:
            return []

        try:
            actors = self.world.get_actors(self.vehicle_ids)
        except Exception:
            return []

        alive_actors = []
        alive_ids = []

        for actor in actors:
            if not is_actor_alive(actor):
                continue

            alive_actors.append(actor)
            alive_ids.append(actor.id)

        self.vehicle_ids = alive_ids
        return alive_actors

    def get_managed_vehicles(self):
        return self._get_managed_vehicles()

    def _load_vehicle_blueprints(self):
        vehicle_bps = self.blueprint_library.filter("vehicle.*")

        filtered_bps = []
        for bp in vehicle_bps:
            if not bp.has_attribute("number_of_wheels"):
                continue

            try:
                wheels = int(bp.get_attribute("number_of_wheels"))
            except Exception:
                continue

            if wheels != 4:
                continue

            # 避免生成自车同款也可以，不需要可以删掉
            if bp.id == EGO_BP_ID:
                continue

            filtered_bps.append(bp)

        print(f"[TRAFFIC] 可用 NPC 车辆蓝图数量: {len(filtered_bps)}")
        return filtered_bps

    def update(self):
        if not TRAFFIC_ENABLED:
            return

        if not is_actor_alive(self.ego_vehicle):
            return

        now = time.time()
        if now - self.last_update_time < TRAFFIC_UPDATE_INTERVAL:
            return

        self.last_update_time = now

        try:
            ego_location = self.ego_vehicle.get_location()
        except RuntimeError:
            return
        except Exception:
            return

        self._destroy_far_vehicles(ego_location)
        self._spawn_nearby_vehicles(ego_location)

    def _destroy_far_vehicles(self, ego_location):
        alive_ids = []

        for vehicle in self._get_managed_vehicles():

            try:
                distance = vehicle.get_location().distance(ego_location)
            except RuntimeError:
                continue
            except Exception:
                continue

            if distance > TRAFFIC_DESPAWN_RADIUS:
                try:
                    vehicle.destroy()
                    print("[TRAFFIC] 销毁远离自车的背景车")
                except RuntimeError:
                    pass
                except Exception as exc:
                    print(f"[TRAFFIC] 销毁背景车失败: {exc}")
            else:
                alive_ids.append(vehicle.id)

        self.vehicle_ids = alive_ids

    def _spawn_nearby_vehicles(self, ego_location):
        existing_vehicles = self._get_managed_vehicles()
        need_count = TRAFFIC_TARGET_COUNT - len(existing_vehicles)

        if need_count <= 0:
            return

        ego_waypoint = self.map.get_waypoint(
            ego_location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )

        if ego_waypoint is None:
            print("[TRAFFIC] 自车附近未找到道路 waypoint，跳过生成背景车")
            return

        candidate_waypoints = self._collect_candidate_waypoints(ego_waypoint)

        if not candidate_waypoints:
            return

        spawned = 0

        for waypoint in candidate_waypoints:
            if spawned >= need_count:
                break

            if waypoint is None:
                continue

            spawn_transform = waypoint.transform
            spawn_transform.location.z += 0.5

            distance_to_ego = spawn_transform.location.distance(ego_location)

            if distance_to_ego < TRAFFIC_MIN_EGO_DISTANCE:
                continue

            if distance_to_ego > TRAFFIC_RADIUS:
                continue

            if self._is_too_close_to_existing_vehicle(
                spawn_transform.location,
                existing_vehicles,
            ):
                continue

            bp = self._choose_vehicle_blueprint()
            if bp is None:
                continue

            npc = self.world.try_spawn_actor(bp, spawn_transform)

            if npc is None:
                continue

            try:
                npc.set_autopilot(NPC_AUTOPILOT, self.traffic_manager.get_port())
                self.traffic_manager.vehicle_percentage_speed_difference(
                    npc,
                    NPC_SPEED_PERCENTAGE_DIFFERENCE,
                )
                self.traffic_manager.distance_to_leading_vehicle(
                    npc,
                    NPC_DISTANCE_TO_LEADING_VEHICLE,
                )
            except Exception as exc:
                print(f"[TRAFFIC] 设置 NPC autopilot 失败: {exc}")

            existing_vehicles.append(npc)
            self.vehicle_ids.append(npc.id)
            spawned += 1

        if spawned > 0:
            print(
                f"[TRAFFIC] 新生成背景车数量: {spawned}, "
                f"当前背景车总数: {len(self.vehicle_ids)}"
            )

    def _collect_candidate_waypoints(self, ego_waypoint):
        candidates = []

        # 前方
        for distance in range(20, int(TRAFFIC_RADIUS), 10):
            next_wps = ego_waypoint.next(float(distance))
            candidates.extend(next_wps)

        # 后方
        for distance in range(20, int(TRAFFIC_RADIUS), 10):
            previous_wps = ego_waypoint.previous(float(distance))
            candidates.extend(previous_wps)

        # 左右相邻车道
        extended_candidates = []

        for wp in candidates:
            extended_candidates.append(wp)

            left_wp = wp.get_left_lane()
            if left_wp is not None and left_wp.lane_type == carla.LaneType.Driving:
                extended_candidates.append(left_wp)

            right_wp = wp.get_right_lane()
            if right_wp is not None and right_wp.lane_type == carla.LaneType.Driving:
                extended_candidates.append(right_wp)

        # 简单打散：避免每次都从同一个点开始生成
        if extended_candidates:
            self.spawn_cursor = (self.spawn_cursor + 3) % len(extended_candidates)
            extended_candidates = (
                extended_candidates[self.spawn_cursor:]
                + extended_candidates[:self.spawn_cursor]
            )

        return extended_candidates

    def _is_too_close_to_existing_vehicle(self, location, vehicles=None):
        if vehicles is None:
            vehicles = self._get_managed_vehicles()

        for vehicle in vehicles:

            try:
                distance = vehicle.get_location().distance(location)
            except RuntimeError:
                continue
            except Exception:
                continue

            if distance < 8.0:
                return True

        return False

    def _choose_vehicle_blueprint(self):
        if not self.vehicle_bps:
            return None

        index = int(time.time() * 1000) % len(self.vehicle_bps)
        bp = self.vehicle_bps[index]

        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", NPC_ROLE_NAME)

        if bp.has_attribute("color"):
            colors = bp.get_attribute("color").recommended_values
            if colors:
                color_index = index % len(colors)
                bp.set_attribute("color", colors[color_index])

        return bp

    def destroy_all(self):
        for vehicle in self._get_managed_vehicles():

            try:
                vehicle.destroy()
            except RuntimeError:
                pass
            except Exception as exc:
                print(f"[TRAFFIC] 销毁背景车失败: {exc}")

        self.vehicle_ids = []
        print("[TRAFFIC] 所有背景交通车已销毁")


    def get_snapshot(self):
        snapshot = []

        for vehicle in self._get_managed_vehicles():
            try:
                state = serialize_actor_state(vehicle)
            except RuntimeError:
                continue
            except Exception as exc:
                print(f"[TRAFFIC] Failed to read NPC state: {exc}")
                continue

            if state is not None:
                snapshot.append(state)

        return snapshot


class ScriptedTrafficManager(BaseTrafficManager):
    def __init__(self, world, ego_vehicle):
        self.world = world
        self.ego_vehicle = ego_vehicle
        self.map = world.get_map()
        self.vehicle_ids = []
        self.blueprint_library = world.get_blueprint_library()
        self.scenario = load_scripted_scenario()
        self.vehicle_configs = self.scenario.get("vehicles", [])
        self.spawned = False
        self.spawn_wall_time = None
        self.spawn_schedule_prepared = False
        self.pending_spawn_entries = []
        self.runtime_states = {}
        print("[TRAFFIC] scripted traffic uses snapped anchor points as route")

        if SCRIPTED_TRAFFIC_CONFIG.get("visualize", True):
            self._draw_scenario()

        print("[TRAFFIC] scripted traffic manager started")

    def _get_runtime_vehicle_config(self, vehicle_config):
        runtime_config = json.loads(json.dumps(vehicle_config))

        if not SCRIPTED_TRAFFIC_CONFIG.get("reverse_route", False):
            return runtime_config

        points = []

        if runtime_config.get("spawn") is not None:
            points.append(runtime_config.get("spawn"))

        points.extend(runtime_config.get("waypoints", []))

        if runtime_config.get("destination") is not None:
            points.append(runtime_config.get("destination"))

        if len(points) < 2:
            return runtime_config

        reversed_points = list(reversed(points))
        reversed_configs = []

        for point_config in reversed_points:
            reversed_point = json.loads(json.dumps(point_config))
            reversed_point["yaw"] = normalize_yaw_deg(
                float(reversed_point.get("yaw", 0.0)) + 180.0
            )
            reversed_configs.append(reversed_point)

        runtime_config["spawn"] = reversed_configs[0]
        runtime_config["destination"] = reversed_configs[-1]
        runtime_config["waypoints"] = reversed_configs[1:-1]
        return runtime_config

    def update(self):
        if not TRAFFIC_ENABLED:
            return

        if not SCRIPTED_TRAFFIC_CONFIG.get("enabled", False):
            return

        if self.spawn_wall_time is None:
            self.spawn_wall_time = time.time()

        if not self.spawn_schedule_prepared:
            self._prepare_spawn_schedule()

        elapsed_since_spawn = time.time() - self.spawn_wall_time
        self._spawn_due_scripted_vehicles(elapsed_since_spawn)
        self._update_scripted_vehicles()

        if (
            self.spawn_schedule_prepared
            and not self.pending_spawn_entries
            and not self.spawned
        ):
            self.spawned = True
            print(f"[TRAFFIC] scripted vehicles spawned: {len(self.vehicle_ids)}")

    def _get_managed_vehicles(self):
        if not self.vehicle_ids:
            return []

        try:
            actors = self.world.get_actors(self.vehicle_ids)
        except Exception:
            return []

        alive_actors = []
        alive_ids = []

        for actor in actors:
            if not is_actor_alive(actor):
                continue

            alive_actors.append(actor)
            alive_ids.append(actor.id)

        self.vehicle_ids = alive_ids
        return alive_actors

    def get_managed_vehicles(self):
        return self._get_managed_vehicles()

    def _build_transform(self, spawn_config):
        if not spawn_config:
            return None

        return carla.Transform(
            carla.Location(
                x=float(spawn_config.get("x", 0.0)),
                y=float(spawn_config.get("y", 0.0)),
                z=float(spawn_config.get("z", 0.5)),
            ),
            carla.Rotation(
                pitch=float(spawn_config.get("pitch", 0.0)),
                yaw=float(spawn_config.get("yaw", 0.0)),
                roll=float(spawn_config.get("roll", 0.0)),
            ),
        )

    def _format_transform_debug(self, transform):
        if transform is None:
            return "None"

        return (
            f"({transform.location.x:.2f}, "
            f"{transform.location.y:.2f}, "
            f"yaw={normalize_yaw_deg(transform.rotation.yaw):.2f})"
        )

    def _log_route_anchor_debug(self, vehicle_config):
        raw_points = [("spawn", vehicle_config.get("spawn"))]

        for index, point_config in enumerate(vehicle_config.get("waypoints", []), start=1):
            raw_points.append((f"wp{index}", point_config))

        raw_points.append(("destination", vehicle_config.get("destination")))

        print(f"[TRAFFIC] anchor debug id={vehicle_config.get('id', 'unknown')}")

        for label, point_config in raw_points:
            raw_transform = self._build_transform(point_config)
            if raw_transform is None:
                print(f"[TRAFFIC]   {label}: raw=None snapped=None")
                continue

            snapped_transform = self._snap_transform_to_driving_lane(raw_transform)
            print(
                f"[TRAFFIC]   {label}: "
                f"raw={self._format_transform_debug(raw_transform)} "
                f"snapped={self._format_transform_debug(snapped_transform)}"
            )

    def _build_route_points(self, vehicle_config):
        points = []

        for point_config in [vehicle_config.get("spawn"), *vehicle_config.get("waypoints", []), vehicle_config.get("destination")]:
            transform = self._build_transform(point_config)
            if transform is None:
                continue
            points.append(self._snap_transform_to_driving_lane(transform))

        return points

    def _create_runtime_state(self, vehicle_config):
        route_points = self._safe_build_runtime_route(vehicle_config)
        segment_lengths = []
        total_length = 0.0

        for start_transform, end_transform in zip(route_points, route_points[1:]):
            dx = end_transform.location.x - start_transform.location.x
            dy = end_transform.location.y - start_transform.location.y
            dz = end_transform.location.z - start_transform.location.z
            length = math.sqrt(dx * dx + dy * dy + dz * dz)
            segment_lengths.append(length)
            total_length += length

        return {
            "config": vehicle_config,
            "style": self._resolve_driving_style(vehicle_config),
            "route_signature": self._build_route_signature(route_points),
            "route_points": route_points,
            "segment_lengths": segment_lengths,
            "total_length": total_length,
            "distance": 0.0,
            "current_speed": 0.0,
            "last_update_time": None,
            "started": False,
            "finished": False,
            "start_logged": False,
            "finish_logged": False,
        }

    def _prepare_spawn_schedule(self):
        self.pending_spawn_entries = []

        for vehicle_config in self.vehicle_configs:
            runtime_config = self._get_runtime_vehicle_config(vehicle_config)
            self._log_route_anchor_debug(runtime_config)
            spawn_transform = self._build_transform(runtime_config.get("spawn"))
            if spawn_transform is None:
                continue

            spawn_transform = self._snap_transform_to_driving_lane(spawn_transform)
            destination_transform = self._build_transform(runtime_config.get("destination"))

            print(
                f"[TRAFFIC] prepare vehicle "
                f"id={runtime_config.get('id', 'unknown')} "
                f"spawn=({spawn_transform.location.x:.2f}, {spawn_transform.location.y:.2f}, yaw={spawn_transform.rotation.yaw:.2f}) "
                f"destination="
                f"{'None' if destination_transform is None else f'({destination_transform.location.x:.2f}, {destination_transform.location.y:.2f}, yaw={destination_transform.rotation.yaw:.2f})'} "
                f"waypoints={len(runtime_config.get('waypoints', []))} "
                f"start_time={float(runtime_config.get('start_time', 0.0)):.2f}"
            )

            self.pending_spawn_entries.append(
                {
                    "runtime_config": runtime_config,
                    "spawn_transform": spawn_transform,
                }
            )

        self.spawn_schedule_prepared = True

    def _spawn_due_scripted_vehicles(self, elapsed_since_spawn):
        remaining_entries = []

        for entry in self.pending_spawn_entries:
            runtime_config = entry["runtime_config"]
            start_time = float(runtime_config.get("start_time", 0.0))

            if elapsed_since_spawn < start_time:
                remaining_entries.append(entry)
                continue

            blueprint_id = runtime_config.get("blueprint", EGO_BP_ID)
            bp = self.blueprint_library.find(blueprint_id)

            role_name = runtime_config.get("role_name", "scripted_traffic")
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", role_name)

            npc = self.world.try_spawn_actor(bp, entry["spawn_transform"])
            if npc is None:
                print(f"[TRAFFIC] scripted vehicle spawn failed: {runtime_config.get('id')}")
                continue

            print(
                f"[TRAFFIC] scripted vehicle spawned "
                f"id={runtime_config.get('id', 'unknown')} actor_id={npc.id} "
                f"at_t={elapsed_since_spawn:.2f}"
            )
            npc.set_simulate_physics(False)
            self.vehicle_ids.append(npc.id)
            self.runtime_states[npc.id] = self._create_runtime_state(runtime_config)

        self.pending_spawn_entries = remaining_entries

    def _resolve_driving_style(self, vehicle_config):
        style = str(vehicle_config.get("driving_style", "normal")).strip().lower()
        if style not in SCRIPTED_DRIVING_STYLE_CONFIGS:
            style = "normal"
        return style

    def _get_style_params(self, state):
        return SCRIPTED_DRIVING_STYLE_CONFIGS.get(
            state.get("style", "normal"),
            SCRIPTED_DRIVING_STYLE_CONFIGS["normal"],
        )

    def _build_route_signature(self, route_points):
        signature = []
        for transform in route_points:
            signature.append(
                (
                    round(float(transform.location.x), 1),
                    round(float(transform.location.y), 1),
                    round(float(transform.location.z), 1),
                )
            )
        return tuple(signature)

    def _safe_build_runtime_route(self, vehicle_config):
        route_points = self._build_route_points(vehicle_config)

        if len(route_points) < 2:
            print(
                f"[TRAFFIC] route points not enough for "
                f"{vehicle_config.get('id', 'unknown')}"
            )

        return route_points

    def _snap_transform_to_driving_lane(self, transform):
        waypoint = self.map.get_waypoint(
            transform.location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )

        if waypoint is None:
            return transform

        return carla.Transform(
            carla.Location(
                x=waypoint.transform.location.x,
                y=waypoint.transform.location.y,
                z=waypoint.transform.location.z + 0.5,
            ),
            carla.Rotation(
                pitch=0.0,
                yaw=waypoint.transform.rotation.yaw,
                roll=0.0,
            ),
        )

    def _deduplicate_route_points(self, route_points):
        if not route_points:
            return []

        deduplicated = [route_points[0]]

        for transform in route_points[1:]:
            previous = deduplicated[-1]
            dx = transform.location.x - previous.location.x
            dy = transform.location.y - previous.location.y
            dz = transform.location.z - previous.location.z
            distance = math.sqrt(dx * dx + dy * dy + dz * dz)

            if distance > 0.2:
                deduplicated.append(transform)

        return deduplicated

    def _update_scripted_vehicles(self):
        if self.spawn_wall_time is None:
            return

        actor_by_id = {actor.id: actor for actor in self._get_managed_vehicles()}
        elapsed_since_spawn = time.time() - self.spawn_wall_time

        for actor_id, state in list(self.runtime_states.items()):
            actor = actor_by_id.get(actor_id)
            if actor is None:
                continue

            self._advance_vehicle(actor, state, elapsed_since_spawn)

        self.vehicle_ids = list(actor_by_id.keys())

    def _find_lead_vehicle_state(self, actor_id, state):
        lead_actor_id = None
        lead_gap = None

        for other_actor_id, other_state in self.runtime_states.items():
            if other_actor_id == actor_id:
                continue
            if other_state.get("finished"):
                continue
            if other_state.get("style") is None:
                continue
            if other_state.get("route_signature") != state.get("route_signature"):
                continue

            gap = float(other_state.get("distance", 0.0)) - float(state.get("distance", 0.0))
            if gap <= 0.0:
                continue

            if lead_gap is None or gap < lead_gap:
                lead_gap = gap
                lead_actor_id = other_actor_id

        if lead_actor_id is None:
            return None, None

        return self.runtime_states.get(lead_actor_id), lead_gap

    def _compute_following_speed(self, actor_id, state, desired_speed, dt):
        style_params = self._get_style_params(state)
        current_speed = max(0.0, float(state.get("current_speed", 0.0)))
        lead_state, lead_gap = self._find_lead_vehicle_state(actor_id, state)

        target_speed = desired_speed
        if lead_state is not None and lead_gap is not None:
            lead_speed = max(0.0, float(lead_state.get("current_speed", 0.0)))
            desired_gap = (
                float(style_params["min_gap"])
                + current_speed * float(style_params["time_headway"])
            )

            if lead_gap <= desired_gap:
                gap_ratio = max(0.0, lead_gap / max(desired_gap, 1e-6))
                target_speed = min(target_speed, lead_speed * gap_ratio)
                if lead_gap < float(style_params["min_gap"]):
                    target_speed = min(target_speed, float(style_params["crawl_speed"]))
            elif lead_gap <= desired_gap * 1.8:
                blend = (lead_gap - desired_gap) / max(desired_gap * 0.8, 1e-6)
                blend = max(0.0, min(1.0, blend))
                target_speed = min(target_speed, lead_speed + (desired_speed - lead_speed) * blend)

        accel = float(style_params["accel"])
        brake = float(style_params["brake"])
        if target_speed >= current_speed:
            current_speed = min(target_speed, current_speed + accel * dt)
        else:
            current_speed = max(target_speed, current_speed - brake * dt)

        state["current_speed"] = max(0.0, current_speed)
        return state["current_speed"]

    def _advance_vehicle(self, actor, state, elapsed_since_spawn):
        if state["finished"]:
            return

        route_points = state["route_points"]
        if len(route_points) < 2:
            return

        desired_speed = max(0.0, float(state["config"].get("speed", 0.0)))

        now = time.time()
        if state["last_update_time"] is None:
            state["last_update_time"] = now

        dt = max(0.0, now - state["last_update_time"])
        state["last_update_time"] = now
        state["started"] = True

        if not state["start_logged"]:
            route_points = state["route_points"]
            start_transform = route_points[0]
            end_transform = route_points[-1]
            print(
                f"[TRAFFIC] vehicle start "
                f"id={state['config'].get('id', 'unknown')} "
                f"style={state.get('style', 'normal')} "
                f"speed={desired_speed:.2f} start_time={float(state['config'].get('start_time', 0.0)):.2f} "
                f"from=({start_transform.location.x:.2f}, {start_transform.location.y:.2f}) "
                f"to=({end_transform.location.x:.2f}, {end_transform.location.y:.2f}) "
                f"route_points={len(route_points)} total_length={state['total_length']:.2f}"
            )
            state["start_logged"] = True

        speed = self._compute_following_speed(
            actor.id,
            state,
            desired_speed,
            dt,
        )

        if speed <= 0.0:
            return

        state["distance"] = min(
            state["total_length"],
            state["distance"] + speed * dt,
        )

        target_transform = self._interpolate_route_transform(state)
        if target_transform is None:
            return

        try:
            actor.set_transform(target_transform)
        except RuntimeError:
            return
        except Exception as exc:
            print(f"[TRAFFIC] scripted vehicle motion failed: {exc}")
            return

        if state["distance"] >= state["total_length"]:
            state["finished"] = True
            if not state["finish_logged"]:
                print(
                    f"[TRAFFIC] vehicle finished "
                    f"id={state['config'].get('id', 'unknown')} "
                    f"distance={state['distance']:.2f}"
                )
                state["finish_logged"] = True

    def _interpolate_route_transform(self, state):
        route_points = state["route_points"]
        segment_lengths = state["segment_lengths"]
        target_distance = state["distance"]

        traversed = 0.0
        for index, segment_length in enumerate(segment_lengths):
            start_transform = route_points[index]
            end_transform = route_points[index + 1]

            if segment_length <= 1e-6:
                traversed += segment_length
                continue

            if traversed + segment_length >= target_distance:
                ratio = (target_distance - traversed) / segment_length
                ratio = max(0.0, min(1.0, ratio))

                x = start_transform.location.x + (end_transform.location.x - start_transform.location.x) * ratio
                y = start_transform.location.y + (end_transform.location.y - start_transform.location.y) * ratio
                z = start_transform.location.z + (end_transform.location.z - start_transform.location.z) * ratio

                dx = end_transform.location.x - start_transform.location.x
                dy = end_transform.location.y - start_transform.location.y
                yaw = math.degrees(math.atan2(dy, dx)) if abs(dx) > 1e-6 or abs(dy) > 1e-6 else start_transform.rotation.yaw

                return carla.Transform(
                    carla.Location(x=x, y=y, z=z),
                    carla.Rotation(
                        pitch=0.0,
                        yaw=yaw,
                        roll=0.0,
                    ),
                )

            traversed += segment_length

        return route_points[-1]

    def _draw_scenario(self):
        debug = self.world.debug
        life_time = float(SCRIPTED_TRAFFIC_CONFIG.get("visualization_life_time", 0.0))

        for vehicle_config in self.vehicle_configs:
            runtime_config = self._get_runtime_vehicle_config(vehicle_config)
            label = runtime_config.get("id", "scripted_vehicle")
            spawn = runtime_config.get("spawn")
            destination = runtime_config.get("destination")
            waypoints = runtime_config.get("waypoints", [])
            planned_route = self._safe_build_runtime_route(runtime_config)

            if spawn:
                spawn_location = self._build_transform(spawn).location
                debug.draw_point(
                    spawn_location,
                    size=0.18,
                    color=carla.Color(0, 255, 0),
                    life_time=life_time,
                )
                debug.draw_string(
                    spawn_location + carla.Location(z=1.0),
                    f"{label}: start",
                    color=carla.Color(0, 255, 0),
                    life_time=life_time,
                )

            for index, waypoint in enumerate(waypoints, start=1):
                waypoint_location = self._build_transform(waypoint).location
                debug.draw_point(
                    waypoint_location,
                    size=0.14,
                    color=carla.Color(255, 255, 0),
                    life_time=life_time,
                )
                debug.draw_string(
                    waypoint_location + carla.Location(z=0.8),
                    f"{label}: wp{index}",
                    color=carla.Color(255, 255, 0),
                    life_time=life_time,
                )

            if destination:
                destination_location = self._build_transform(destination).location
                debug.draw_point(
                    destination_location,
                    size=0.18,
                    color=carla.Color(255, 0, 0),
                    life_time=life_time,
                )
                debug.draw_string(
                    destination_location + carla.Location(z=1.0),
                    f"{label}: end",
                    color=carla.Color(255, 0, 0),
                    life_time=life_time,
                )

            for start_transform, end_transform in zip(planned_route, planned_route[1:]):
                debug.draw_line(
                    start_transform.location,
                    end_transform.location,
                    thickness=0.08,
                    color=carla.Color(0, 255, 255),
                    life_time=life_time,
                )

    def destroy_all(self):
        for vehicle in self._get_managed_vehicles():
            try:
                vehicle.destroy()
            except RuntimeError:
                pass
            except Exception as exc:
                print(f"[TRAFFIC] scripted vehicle destroy failed: {exc}")

        self.vehicle_ids = []
        self.spawned = False

    def get_snapshot(self):
        snapshot = []

        for vehicle in self._get_managed_vehicles():
            try:
                runtime_state = self.runtime_states.get(vehicle.id, {})
                state = serialize_actor_state(
                    vehicle,
                    speed_override=runtime_state.get("current_speed"),
                )
            except RuntimeError:
                continue
            except Exception as exc:
                print(f"[TRAFFIC] Failed to read scripted NPC state: {exc}")
                continue

            if state is not None:
                snapshot.append(state)

        return snapshot


def create_traffic_manager(world, ego_vehicle):
    if not TRAFFIC_ENABLED:
        return None

    if TRAFFIC_MODE == "dynamic":
        return DynamicTrafficManager(world, ego_vehicle)

    if TRAFFIC_MODE == "scripted":
        return ScriptedTrafficManager(world, ego_vehicle)

    raise ValueError(f"Unsupported traffic mode: {TRAFFIC_MODE}")


def wait_for_ego_position(world):
    tracking_state["waypoint"] = None
    tracking_state["target_yaw"] = None
    reset_collision_state()
    reset_runtime_score_state()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((TCP_HOST, TCP_PORT))
    server.listen(1)

    print(f"[TCP] 已启动 TCP Server: {TCP_HOST}:{TCP_PORT}")
    print("[TCP] 等待自车连接...")

    conn, addr = server.accept()
    print(f"[TCP] 自车已连接: {addr}")

    buffer = ""
    ego_vehicle = None
    collision_sensor = None
    attached_sensors = []
    background_traffic_manager = None
    start_sent = False

    try:
        while True:
            if not start_sent:
                print("[TCP] 等待自车心跳...")
            else:
                print("[TCP] 等待自车上报位置...")

            data = conn.recv(4096)

            if not data:
                print("[TCP] 自车连接断开")
                break

            buffer += data.decode("utf-8")

            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()

                if not line:
                    continue

                try:
                    if collision_state["collided"]:
                        print("[COLLISION] 检测到自车碰撞，准备退出")
                        return

                    msg = json.loads(line)

                    msg_type = msg.get("type", EGO_STATE_TYPE)

                    if msg_type == HEARTBEAT_TYPE:
                        response = {
                            "type": CONTROL_TYPE,
                            "command": START_COMMAND,
                            "message": "server_ready",
                            "ego_route": get_ego_route_payload(),
                        }
                        conn.sendall((json.dumps(response) + "\n").encode("utf-8"))
                        start_sent = True
                        print("[TCP] 收到客户端心跳，已下发 start 指令")
                        print(f"[TCP] handshake route payload={response['ego_route']}")
                        continue

                    if not start_sent:
                        response = {
                            "type": CONTROL_TYPE,
                            "command": "wait",
                            "message": "waiting_for_heartbeat",
                        }
                        conn.sendall((json.dumps(response) + "\n").encode("utf-8"))
                        print("[TCP] 未完成握手，忽略位置帧")
                        continue

                    if msg_type != EGO_STATE_TYPE:
                        print(f"[TCP] 未知消息类型: {msg_type}")
                        continue

                    lat = msg.get("lat")
                    lon = msg.get("lon")
                    x = msg.get("x")
                    y = msg.get("y")
                    alt = msg.get("alt", 0.0)
                    raw_yaw = msg.get("yaw")
                    raw_speed = msg.get("speed")
                    coordinate_type = msg.get("coordinate_type", "gps")
                    yaw = raw_yaw if raw_yaw is not None else 0.0
                    speed = raw_speed if raw_speed is not None else None
                    route_completion = msg.get("route_completion")

                    if coordinate_type == "local":
                        if x is None or y is None:
                            print("[TCP] local frame message missing x/y, skip")
                            continue
                        raw_transform = local_global_info_to_carla_transform(
                            x=x,
                            y=y,
                            yaw_rad=yaw,
                        )
                        sumo_x = raw_transform.location.x
                        sumo_y = -raw_transform.location.y
                    else:
                        if lat is None or lon is None:
                            print("[TCP] 缺少 lat/lon，跳过该帧")
                            continue

                        raw_transform, sumo_x, sumo_y = gps_to_carla_transform(
                            lat=lat,
                            lon=lon,
                            alt=alt,
                            yaw=yaw,
                        )

                    nearest_road_transform, road_center_distance = measure_distance_to_road_center(
                        world,
                        raw_transform,
                    )
                    update_runtime_score(
                        on_road=nearest_road_transform is not None,
                        route_completion=route_completion,
                    )
                    append_runtime_history(
                        speed=speed,
                        yaw_deg=(
                            math.degrees(float(raw_yaw))
                            if raw_yaw is not None
                            else None
                        ),
                        route_completion=route_completion,
                    )
                    runtime_score_state["ego_motion_state"] = estimate_motion_state(
                        runtime_score_state["ego_motion_state"],
                        raw_transform.location,
                        time.time(),
                    )

                    target_transform = choose_target_transform(world, raw_transform)

                    if ego_vehicle is None:
                        ego_vehicle = spawn_ego_vehicle(world, target_transform)
                        collision_sensor = attach_collision_sensor(world, ego_vehicle)
                        attached_sensors = attach_configured_sensors(world, ego_vehicle)
                        enable_front_camera_preview(attached_sensors)

                        if TRAFFIC_ENABLED:
                            background_traffic_manager = create_traffic_manager(
                                world,
                                ego_vehicle,
                            )
                    else:
                        ego_vehicle.set_transform(target_transform)

                    if background_traffic_manager is not None:
                        background_traffic_manager.update()
                        detect_ttc_and_cooperativeness(
                            ego_vehicle,
                            background_traffic_manager,
                        )

                    traffic_snapshot = []
                    if background_traffic_manager is not None:
                        traffic_snapshot = background_traffic_manager.get_snapshot()

                    if not is_actor_alive(ego_vehicle):
                        raise RuntimeError("ego vehicle is no longer alive")

                    collided_vehicle = detect_background_collision(
                        ego_vehicle,
                        background_traffic_manager,
                    )
                    if collided_vehicle is not None:
                        collision_state["collided"] = True
                        collision_state["frame"] = None
                        collision_state["other_actor_id"] = collided_vehicle.id
                        collision_state["other_actor_type"] = collided_vehicle.type_id
                        if runtime_score_state["scorer"] is not None:
                            collision_distance = ego_vehicle.get_transform().location.distance(
                                collided_vehicle.get_transform().location
                            )
                            runtime_score_state["scorer"].record_collision(
                                collision_state["other_actor_type"] or "",
                                message=(
                                    "Collision detected by overlap check with "
                                    f"{collision_state['other_actor_type'] or 'unknown actor'}"
                                ),
                                actor_id=collision_state["other_actor_id"],
                                distance=round(collision_distance, 6),
                                timestamp=time.time(),
                            )
                        print("[COLLISION] manual overlap detected between ego and background vehicle")
                        print(f"[COLLISION] other_actor_id={collision_state['other_actor_id']}")
                        print(f"[COLLISION] other_actor_type={collision_state['other_actor_type']}")
                        return

                    current_transform = ego_vehicle.get_transform()
                    follow_ego_with_spectator(world, current_transform)
                    render_front_camera_preview()

                    response = {
                        "ok": True,
                        "type": "traffic_state",
                        "ego": {
                            "location": {
                                "x": current_transform.location.x,
                                "y": current_transform.location.y,
                                "z": current_transform.location.z,
                            },
                            "rotation": {
                                "pitch": current_transform.rotation.pitch,
                                "yaw": current_transform.rotation.yaw,
                                "roll": current_transform.rotation.roll,
                            },
                        },
                        "background_traffic": traffic_snapshot,
                    }
                    conn.sendall((json.dumps(response) + "\n").encode("utf-8"))

                    # print("跟随自车位置")
                    # print("[TCP] 已同步自车位置:")
                    # print(f"      lat       = {lat}")
                    # print(f"      lon       = {lon}")
                    # print(f"      alt       = {alt}")
                    # print(f"      yaw       = {yaw}")
                    # print(f"      speed     = {speed}")
                    # print(f"      sumo_x    = {sumo_x:.3f}")
                    # print(f"      sumo_y    = {sumo_y:.3f}")
                    # print(f"      raw_x     = {raw_transform.location.x:.3f}")
                    # print(f"      raw_y     = {raw_transform.location.y:.3f}")

                    # if nearest_road_transform is not None:
                    #     print(f"      road_x    = {nearest_road_transform.location.x:.3f}")
                    #     print(f"      road_y    = {nearest_road_transform.location.y:.3f}")
                    #     print(f"      road_gap  = {road_center_distance:.3f}")
                    # else:
                    #     print("      road_x    = None")
                    #     print("      road_y    = None")
                    #     print("      road_gap  = None")
                except json.JSONDecodeError:
                    print(f"[TCP] JSON 解析失败: {line}")

                except Exception as exc:
                    print(f"[ERROR] 同步自车失败: {exc}")

            time.sleep(0.01)

    except ConnectionResetError:
        print("[TCP] 自车连接被重置")

    finally:
        tracking_state["waypoint"] = None
        tracking_state["target_yaw"] = None

        if is_actor_alive(collision_sensor):
            collision_sensor.stop()
            collision_sensor.destroy()
            print("[COLLISION] 自车碰撞传感器已销毁")

        destroy_attached_sensors(attached_sensors)
        close_front_camera_preview()

        if background_traffic_manager is not None:
            background_traffic_manager.destroy_all()

        if is_actor_alive(ego_vehicle):
            ego_vehicle.destroy()
            print("[CARLA] 自车已销毁")

        conn.close()
        server.close()
        print("[TCP] TCP Server 已关闭")

        score_result = finalize_runtime_score(timed_out=False)
        if score_result is not None:
            elapsed = 0.0
            if runtime_score_state["start_time"] is not None:
                elapsed = time.time() - runtime_score_state["start_time"]
            print(format_score_report(score_result).rstrip())
            print(f"[LEADERBOARD SCORE] session_duration_sec={elapsed:.3f}")
            save_score_visualization(score_result)


def main():
    print("[CARLA] 正在连接 CARLA Server...")

    if TRAFFIC_MODE == "scripted" and GlobalRoutePlanner is None:
        print("[TRAFFIC] warning: 'agents' module is unavailable")
        print("[TRAFFIC] scripted traffic will run in fallback mode without map route planning")

    client = carla.Client(CARLA_HOST, CARLA_PORT)
    client.set_timeout(20.0)

    world = load_xodr_map(client, XODR_PATH)

    print("[SYSTEM] CARLA 地图已就绪")
    print("[SYSTEM] 进入等待自车上报状态")

    if ROS2_ENABLED:
        print("[SYSTEM] ROS2 mode: waiting for /global_info and publishing /obs_info")
        wait_for_ego_position_ros2(world)
    else:
        print("[SYSTEM] TCP mode: waiting for ego state")
        wait_for_ego_position(world)


if __name__ == "__main__":
    main()

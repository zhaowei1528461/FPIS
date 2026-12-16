"""Run the existing Nanhu web platform with a local SUMO simulator."""
import argparse
import json
import logging
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from agent import LiveFile, Replay, VehicleAgent
from carla_scene import MapProjection, PoseOutsideMap
from platform_core import MemoryStore, Platform, number
from worker import Worker
from sumo_traffic import Traffic, route_config

DEFAULT_CONFIG = Path(__file__).with_name("config.sumo.json")
LOG = logging.getLogger(__name__)


def read_sumo_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    for name in ("cfg", "xodr"):
        config["sumo"][name] = str((path.parent / config["sumo"][name]).resolve())
    for name in ("live_state", "task_state", "control_ready_file", "background_output", "replay_csv"):
        config["agent"][name] = str((path.parent / config["agent"][name]).resolve())
    rates = config["frequencies"]
    number(rates["ego"], "ego frequency", 1, 100)
    number(rates["sumo"], "SUMO frequency", 1, 100)
    number(rates["background"], "background frequency", 1, rates["sumo"])
    number(rates["web"], "web frequency", 1, 100)
    return config


class SumoScene:
    mode = "sumo"
    EGO = "nanhu-ego"

    def __init__(self, settings, tick_hz):
        if os.environ.get("SUMO_HOME"):
            tools = Path(os.environ["SUMO_HOME"]) / "tools"
            if (tools / "traci").is_dir():
                sys.path.insert(0, str(tools))
        import sumolib
        import traci

        self.settings = settings
        self.traci = traci
        self.sumolib = sumolib
        self.binary = sumolib.checkBinary("sumo-gui" if settings.get("gui") else "sumo")
        self.step_size = 1 / tick_hz
        self.projection = MapProjection(settings["xodr"], 0, 0)
        cfg = Path(settings["cfg"])
        net_name = ET.parse(cfg).getroot().find("./input/net-file").get("value")
        self.net = sumolib.net.readNet(str(cfg.parent / net_name))
        self.offset_x, self.offset_y = self.net.getLocationOffset()
        self.connection = self.workdir = None
        self.frame = 0

    def open_task(self, command):
        self.close_task()
        self.workdir = TemporaryDirectory(prefix="nanhu-sumo-")
        cfg = route_config(self.settings["cfg"], self.workdir.name)
        label = uuid4().hex
        args = [self.binary, "-c", str(cfg), "--step-length", str(self.step_size),
                "--seed", str(self.settings["seed"]), "--no-step-log", "true", "--duration-log.disable", "true"]
        if self.settings.get("gui"):
            args.extend(("--start", "--quit-on-end"))
        try:
            self.traci.start(args, label=label, doSwitch=False, numRetries=5, stdout=subprocess.DEVNULL)
            self.connection = self.traci.getConnection(label)
            self.traffic = Traffic(self.connection, self.net, self.settings["routes"],
                                   self.settings["background_type"])
            self.count = command["background"]["vehicle_count"]
            self.frame = 0
        except BaseException:
            self.close_task()
            raise

    def position(self, actor):
        x, y = self.connection.vehicle.getPosition(actor)
        lat, lon = self.projection.inverse(x - self.offset_x, -(y - self.offset_y))
        return {"latitude": lat, "longitude": lon}

    def backgrounds(self):
        vehicle = self.connection.vehicle
        return [{**self.position(actor), "id": int(actor.rsplit("-", 1)[1]), "sumo_id": actor, "route_id": self.traffic.route_by_id[actor],
                 "vehicle_type": vehicle.getTypeID(actor), "speed": vehicle.getSpeed(actor),
                 "heading": vehicle.getAngle(actor) % 360, "length": vehicle.getLength(actor),
                 "width": vehicle.getWidth(actor)} for actor in sorted(self.traffic.active_ids())]

    def tick(self, ego):
        gps, motion = ego["position"], ego["motion"]
        x, carla_y = self.projection.forward(gps["latitude"], gps["longitude"])
        xy = x + self.offset_x, -carla_y + self.offset_y
        lanes = [(lane, distance) for lane, distance in self.net.getNeighboringLanes(
            *xy, r=self.settings["snap_m"], includeJunctions=True) if lane.allows("passenger")]
        if not lanes:
            raise PoseOutsideMap("自车定位超出 SUMO 路网范围，等待有效定位")
        vehicle = self.connection.vehicle
        if self.EGO not in vehicle.getIDList():
            lane, _ = min(lanes, key=lambda item: item[1])
            edge = lane.getEdge()
            if edge.getID().startswith(":"):
                lane, _ = min(((lane, distance) for lane, distance in lanes
                               if not lane.getEdge().getID().startswith(":")), key=lambda item: item[1],
                              default=(None, None))
                if lane is None:
                    raise PoseOutsideMap("主车镜像需要先在普通车道初始化")
                edge = lane.getEdge()
            route_id = "ego-mirror-" + edge.getID()
            if route_id not in self.connection.route.getIDList():
                self.connection.route.add(route_id, [edge.getID()])
            vehicle.add(self.EGO, route_id, self.settings["ego_type"], departLane=str(lane.getIndex()))
            vehicle.setSpeedMode(self.EGO, 0)
            vehicle.setLaneChangeMode(self.EGO, 0)
        vehicle.moveToXY(self.EGO, "", -1, *xy, angle=motion["heading"], keepRoute=2)
        vehicle.setSpeed(self.EGO, motion["speed"])
        if self.frame % max(1, round(.5 / self.step_size)) == 0:
            self.traffic.fill(self.count, xy, self.settings["min_spawn_distance_m"], self.settings["spawn_radius_m"])
        self.connection.simulationStep()
        self.frame += 1
        return self.frame, self.backgrounds()

    def close_task(self):
        try:
            if self.connection is not None:
                self.connection.close()
        except (self.traci.exceptions.FatalTraCIError, self.traci.exceptions.TraCIException, OSError) as error:
            LOG.warning("SUMO connection already closed: %s", error)
        finally:
            self.connection = None
            if self.workdir is not None:
                self.workdir.cleanup()
                self.workdir = None


    close = close_task


def create_local_app(config):
    from backend import create_app
    from run_platform import LocalServices

    platform = Platform(MemoryStore(), config["vehicle_id"], config["map_id"],
                        staged=True, background_mode="sumo")
    rates = config["frequencies"]
    settings = config["agent"]
    source_mode = settings["source"]
    if source_mode == "live":
        source = LiveFile(settings["live_state"])
    elif source_mode == "ros2":
        from ros_input import RosInput
        source = RosInput(settings["ros_topic"], settings["ros_speed_scale"], settings["ros_heading_offset_deg"])
    elif source_mode == "csv":
        source = Replay(settings["replay_csv"], settings["yaw_offset_deg"], settings["yaw_scale"])
    else:
        raise ValueError("agent.source must be live, ros2 or csv")
    web_url = "http://127.0.0.1:" + str(config["web"]["port"])
    agent = VehicleAgent(platform, source, settings["background_output"], control_ready_api=web_url,
                         task_path=settings["task_state"],
                         control_ready_path=None if source_mode == "csv" else settings["control_ready_file"])
    scene = SumoScene(config["sumo"], rates["sumo"])
    worker = Worker(platform, scene, rates["sumo"], rates["background"])
    return create_app(platform, rates["web"], LocalServices(platform, worker, rates, agent),
                      local_scenario={**config["scenario"], "ego_source": source_mode})


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--source", choices=("live", "ros2", "csv"))
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    config = read_sumo_config(args.config)
    config["sumo"]["gui"] = args.gui
    if args.source:
        config["agent"]["source"] = args.source
    if args.port:
        config["web"]["port"] = args.port
    uvicorn.run(create_local_app(config), workers=1, **config["web"])


if __name__ == "__main__":
    main()

import argparse
import json
import logging
import os
import time
from pathlib import Path
from threading import Event, Thread

from agent import LiveFile, Replay, VehicleAgent
from platform_core import MemoryStore, Platform
from storage import RedisStore
from vehicle_transport import vehicle_tunnel
from worker import DemoScene, Worker

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)


def read_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if "carla" in config:
        sumo = config.setdefault("sumo", {})
        sumo.setdefault("cfg", str(ROOT.parents[1] / "nanhu_map" / "nanhu.sumocfg"))
        sumo.setdefault("bridge", str(ROOT.parents[1] / "sumo_carla_cosim"))
    for group, names in (("agent", ("replay_csv", "live_state", "background_output",
                                   "task_state", "control_ready_file")),
                         ("carla", ("xodr",)), ("sumo", ("cfg", "bridge"))):
        settings = config.get(group, {})
        for name in names:
            value = settings.get(name)
            if value:
                settings[name] = str((path.parent / value).resolve())
    for name, hz in config["frequencies"].items():
        if type(hz) not in (int, float) or not 0 < hz <= 100:
            raise ValueError(f"Invalid {name} frequency: {hz}")
    if ("carla" in config and
            config["frequencies"]["background"] > config["frequencies"]["carla"]):
        raise ValueError("Background frequency cannot exceed CARLA tick frequency")
    return config


def redis_connection_url(config):
    url = config["redis"]["url"]
    return url if "ssh" in config else os.environ.get("NANHU_REDIS_URL", url)


def loop(component, hz, platform, stop, topics, recoverable=(), *, tunnel=None):
    period = 1 / hz
    subscription = None
    due = time.monotonic()
    background_notice = getattr(component, "background_notice", None)
    background_channel = None
    if background_notice and "background" in topics and isinstance(platform.store, RedisStore):
        background_channel = platform.store.channel_prefix + platform.channels["background"]
    try:
        while not stop.is_set():
            if tunnel is not None and tunnel.poll() is not None:
                raise RuntimeError(f"SSH forwarding exited with code {tunnel.returncode}")
            try:
                if subscription is None and isinstance(platform.store, RedisStore):
                    subscription = platform.store.listen(*(platform.channels[topic] for topic in topics))
                delay = due - time.monotonic()
                if delay > 0:
                    if subscription is None:
                        stop.wait(delay)
                    else:
                        message = subscription.get_message(timeout=delay)
                        if background_channel and message and message.get("channel") == background_channel:
                            background_notice(time.monotonic())
                    continue
                now = time.monotonic()
                component.step(now)
                due = due + period if now - due < period else now + period
            except recoverable as error:
                LOG.warning("Redis unavailable (%s). Reconnecting from the latest task state.", type(error).__name__)
                connection_lost = getattr(component, "connection_lost", None)
                if connection_lost:
                    connection_lost()
                if subscription is not None:
                    subscription.close()
                    subscription = None
                stop.wait(1)
                due = time.monotonic()
    finally:
        if subscription is not None:
            subscription.close()


class LocalServices:
    def __init__(self, platform, worker, rates, agent=None, recoverable=()):
        self.stop = Event()
        self.worker = worker
        self.agent = agent
        self.threads = [
            Thread(target=loop, args=(worker, rates.get("sumo", rates.get("carla")), platform, self.stop,
                                      ("control", "ego"), recoverable), daemon=True),
        ]
        if agent is not None:
            self.threads.append(Thread(target=loop, args=(agent, rates["ego"], platform,
                                                          self.stop, ()), daemon=True))

    def start(self):
        for thread in self.threads:
            thread.start()

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join()
        try:
            self.worker.scene.close()
        finally:
            if self.agent:
                self.agent.connection_lost()
                close_source = getattr(self.agent.source, "close", None)
                if close_source:
                    close_source()


def main():
    parser = argparse.ArgumentParser(description="South Lake vehicle–CARLA testing platform")
    parser.add_argument("mode", choices=("demo", "backend", "agent", "worker", "server"))
    parser.add_argument("--config", default=ROOT / "config.json")
    parser.add_argument("--source", choices=("csv", "live", "ros2"))
    parser.add_argument("--scene", choices=("carla", "cosim", "demo"))
    parser.add_argument("--sumo-gui", action="store_true", help="Show the SUMO GUI in co-simulation mode")
    parser.add_argument("--background-output", type=Path, help="Write background snapshots for CSV or live testing")
    parser.add_argument("--simulate-control-ready", metavar="WEB_URL",
                        help="Send a simulated control-ready signal via WEB_URL during CSV replay")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = read_config(args.config)
    if args.mode != "agent" and "carla" not in config:
        parser.error("The vehicle configuration is for agent mode. Use config.json for other modes.")
    agent_config = config["agent"]
    web_url = agent_config.get("web_url")
    args.source = args.source or (agent_config.get("source", "csv") if args.mode == "agent" else "csv")
    if args.source not in ("csv", "live", "ros2"):
        parser.error("agent.source must be csv, live or ros2")
    simulate_ready = agent_config.get("simulate_control_ready", False) if args.mode == "agent" else False
    if type(simulate_ready) is not bool:
        parser.error("agent.simulate_control_ready must be true or false")
    if (args.simulate_control_ready or simulate_ready) and (args.mode != "agent" or args.source != "csv"):
        parser.error("Simulated control readiness requires agent mode with the CSV source")
    ready_path = (agent_config.get("control_ready_file")
                  if args.mode == "agent" and not simulate_ready and not args.simulate_control_ready else None)
    ready_url = args.simulate_control_ready or (web_url if simulate_ready or ready_path else None)
    if (simulate_ready or ready_path) and not ready_url:
        parser.error("agent.web_url is required for control readiness")
    rates = config["frequencies"]
    topics = config["redis"]
    redis_url = redis_connection_url(config)
    recoverable = ()
    if args.mode == "demo":
        store = MemoryStore()
    else:
        from redis.exceptions import ConnectionError, TimeoutError

        recoverable = (ConnectionError, TimeoutError)
        store = RedisStore(redis_url,
                           topics["key_prefix"], topics["channel_prefix"])

    scene_mode = args.scene or ("cosim" if args.mode == "server" else "carla")
    background_mode = ("sumo" if scene_mode == "cosim" else "traffic_manager") if args.mode == "server" else None
    platform = Platform(store, config["vehicle_id"], config["map_id"], config["max_background"],
                        config["freshness_ms"], config["history_limit"], topics["channels"],
                        staged=args.mode == "server", background_mode=background_mode)
    def get_agent():
        if args.source == "ros2":
            from ros_input import RosInput
            source = RosInput(agent_config["ros_topic"], agent_config["ros_speed_scale"],
                              agent_config["ros_heading_offset_deg"])
        elif args.source == "live":
            source = LiveFile(agent_config["live_state"])
        else:
            source = Replay(agent_config["replay_csv"], agent_config["yaw_offset_deg"], agent_config["yaw_scale"])
        output = args.background_output
        if output is None and (args.source != "csv" or "source" in agent_config):
            output = agent_config.get("background_output")
        return VehicleAgent(platform, source, output, control_ready_api=ready_url,
                            task_path=agent_config.get("task_state"), control_ready_path=ready_path)

    def get_worker(scene):
        return Worker(platform, scene, rates["carla"], rates["background"], config["carla"]["interpolation_ms"])

    def get_scene():
        if scene_mode == "demo":
            return DemoScene()
        if scene_mode == "cosim":
            from cosim_scene import CosimScene
            if args.sumo_gui:
                config["sumo"]["gui"] = True
            return CosimScene(config["carla"], config["sumo"], config["map_id"],
                              rates["carla"], config["vehicle_id"])
        from carla_scene import CarlaScene
        return CarlaScene(config["carla"], config["map_id"], rates["carla"], config["vehicle_id"])

    if args.mode in ("demo", "backend", "server"):
        import uvicorn
        from backend import create_app

        if args.mode == "server":
            from redis.exceptions import AuthenticationError
            from server_runtime import SimulationServices, carla_listening

            def redis_ready():
                try:
                    return store.client.ping()
                except AuthenticationError:
                    raise RuntimeError("Redis credentials were rejected") from None
                except recoverable:
                    return False

            with SimulationServices(config.get("server", {})) as dependencies:
                dependencies.ensure("redis", redis_ready)
                if scene_mode != "demo":
                    dependencies.ensure("carla", lambda: carla_listening(config["carla"]))
                services = LocalServices(platform, get_worker(get_scene()), rates, recoverable=recoverable)
                uvicorn.run(create_app(platform, rates["web"], services), workers=1, **config["web"])
            return
        if args.mode == "demo" and args.source != "csv":
            parser.error("demo mode requires the CSV replay source")
        services = LocalServices(platform, get_worker(DemoScene()), rates,
                                 agent=get_agent()) if args.mode == "demo" else None
        uvicorn.run(create_app(platform, rates["web"], services), **config["web"])
        return

    stop = Event()
    if args.mode == "agent":
        try:
            with vehicle_tunnel(config.get("ssh"), redis_url, web_url) as tunnel:
                agent = get_agent()
                try:
                    agent.connection_lost()
                    loop(agent, rates["ego"], platform, stop, ("control", "background"), recoverable, tunnel=tunnel)
                finally:
                    agent.connection_lost()
                    close_source = getattr(agent.source, "close", None)
                    if close_source:
                        close_source()
        except KeyboardInterrupt:
            pass
    else:
        scene = get_scene()
        try:
            loop(get_worker(scene), rates["carla"], platform, stop, ("control", "ego"), recoverable)
        except KeyboardInterrupt:
            pass
        finally:
            scene.close()


if __name__ == "__main__":
    main()

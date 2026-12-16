import math
import xml.etree.ElementTree as ET
from pathlib import Path


def route_config(source, directory):
    """Reuse the network, vehicle types and routes in an empty task scenario."""
    source = Path(source).resolve()
    directory = Path(directory)
    original = ET.parse(source).getroot()
    network = original.find("./input/net-file")
    route_files = original.find("./input/route-files")
    if network is None or route_files is None:
        raise ValueError("SUMO config must specify its network and route files")
    routes = ET.Element("routes")
    for name in route_files.get("value").split(","):
        source_routes = ET.parse(source.parent / name.strip()).getroot()
        for entry in source_routes:
            if entry.tag in ("vType", "vTypeDistribution", "route", "routeDistribution"):
                routes.append(entry)
    routes_path = directory / "task.rou.xml"
    ET.ElementTree(routes).write(routes_path, encoding="utf-8", xml_declaration=True)

    config = ET.Element("configuration")
    inputs = ET.SubElement(config, "input")
    ET.SubElement(inputs, "net-file", value=str((source.parent / network.get("value")).resolve()))
    ET.SubElement(inputs, "route-files", value=str(routes_path.resolve()))
    processing = ET.SubElement(config, "processing")
    ET.SubElement(processing, "max-depart-delay", value="10")
    output = directory / "task.sumocfg"
    ET.ElementTree(config).write(output, encoding="utf-8", xml_declaration=True)
    return output


class Traffic:
    def __init__(self, connection, net, route_ids, vehicle_type):
        self.connection = connection
        self.vehicle_type = vehicle_type
        self.routes = []
        self.route_by_id = {}
        self.serial = 0
        for route in route_ids:
            first_edge = connection.route.getEdges(route)[0]
            lane = next((lane for lane in net.getEdge(first_edge).getLanes()
                         if lane.allows("passenger") and lane.getLength() >= 5), None)
            if lane is not None:
                self.routes.append((route, lane.getIndex(), lane.getShape()[0]))
        if not self.routes:
            raise ValueError("No configured SUMO routes have usable passenger departure lanes")

    def active_ids(self):
        return self.route_by_id.keys() & set(self.connection.vehicle.getIDList())

    def fill(self, target, ego_xy, minimum, radius):
        active = self.active_ids()
        pending = set(self.connection.simulation.getPendingVehicles())
        self.route_by_id = {actor: route for actor, route in self.route_by_id.items()
                            if actor in active or actor in pending}
        if len(self.route_by_id) >= target:
            return
        distances = [(math.hypot(point[0] - ego_xy[0], point[1] - ego_xy[1]), route, lane)
                     for route, lane, point in self.routes]
        safe = sorted(candidate for candidate in distances if candidate[0] >= minimum)
        nearby = [candidate for candidate in safe if candidate[0] <= radius]
        candidates = nearby or safe
        if not candidates:
            return
        _, route, lane = candidates[self.serial % len(candidates)]
        actor = f"nanhu-bg-{self.serial + 1}"
        self.connection.vehicle.add(actor, route, typeID=self.vehicle_type, depart="now",
                                    departLane=str(lane), departPos="base", departSpeed="desired")
        self.serial += 1
        self.route_by_id[actor] = route

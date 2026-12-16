"""Export the repository's OpenDRIVE driving lanes as a local geographic base map."""
import argparse
import json
import sys
from pathlib import Path

from carla_scene import MapProjection
from run_platform import ROOT, read_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "frontend" / "map.geojson")
    args = parser.parse_args()
    config = read_config(args.config)["carla"]
    repository = ROOT.parents[1]
    sys.path.insert(0, str(repository / "sumo_carla_cosim"))
    from global_planner.xodr import OpenDriveMap
    from python_onsite.road_map import build_road_map

    projection = MapProjection(config["xodr"], config["offset_x"], config["offset_y"], config.get("projection"))
    lanes = build_road_map(OpenDriveMap(config["xodr"]), resolution=2.0)
    features = []
    all_points = []
    def geographic(points):
        for x, y in points:
            lat, lon = projection.inverse(x, y)
            yield [round(lon, 8), round(lat, 8)]

    for lane in lanes["lanes"]:
        coordinates = list(geographic(lane["centerline"]))
        surface = list(geographic(lane["polygon"]))
        surface.append(surface[0])
        all_points.extend(surface)
        features.append({"type": "Feature", "properties": {"id": lane["id"]},
                         "geometry": {"type": "LineString", "coordinates": coordinates}})
        features.append({"type": "Feature", "properties": {"id": lane["id"]},
                         "geometry": {"type": "Polygon", "coordinates": [surface]}})
    lon, lat = zip(*all_points)
    body = {"type": "FeatureCollection", "bbox": [min(lon), min(lat), max(lon), max(lat)],
            "map_id": projection.map_name, "source": lanes["source"], "features": features}
    args.output.write_text(json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Exported {len(lanes['lanes'])} driving lane surfaces to {args.output.name}")


if __name__ == "__main__":
    main()

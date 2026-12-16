"""OpenDRIVE world loading, without OpenCDA scenario or vehicle managers."""
from pathlib import Path
import xml.etree.ElementTree as ET
import carla


def load_customized_world(xodr_path, client):
    data = Path(xodr_path).read_text(encoding='utf-8')
    world=client.get_world()
    if _normalized_xodr(world.get_map().to_opendrive())==_normalized_xodr(data):
        return world
    parameters=carla.OpendriveGenerationParameters(
            vertex_distance=2.0, max_road_length=500.0,
            wall_height=0.0, additional_width=0.6,
            smooth_junctions=False, enable_mesh_visibility=True)
    parameters.enable_pedestrian_navigation=False
    return client.generate_opendrive_world(data,parameters)


def _normalized_xodr(data):
    root=ET.fromstring(data)
    for element in root.iter():
        element.attrib=dict(sorted(element.attrib.items()))
        if element.text is not None:element.text=element.text.strip() or None
        element.tail=None
    return ET.tostring(root,encoding='utf-8')

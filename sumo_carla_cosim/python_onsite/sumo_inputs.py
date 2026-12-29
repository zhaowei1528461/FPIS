"""Create isolated SUMO inputs without its automatic ego vehicle."""
from pathlib import Path
import xml.etree.ElementTree as ET


def prepare_background_config(cfg_file,directory,ego_id='Auto',*,net_file=None):
    cfg_file=Path(cfg_file).resolve()
    directory=Path(directory).resolve()
    directory.mkdir(parents=True,exist_ok=True)
    tree=ET.parse(str(cfg_file))
    root=tree.getroot()
    routes=root.find('./input/route-files')
    if routes is None:
        raise ValueError('SUMO route-files missing')
    result=[]
    for index,name in enumerate(routes.get('value').split(',')):
        source=cfg_file.parent/name.strip()
        route_tree=ET.parse(str(source))
        for vehicle in list(route_tree.getroot().findall('vehicle')):
            if vehicle.get('id')==ego_id:
                route_tree.getroot().remove(vehicle)
        for tag in ('vType','vehicle','flow'):
            for element in route_tree.getroot().iter(tag):
                element.set('color','0,255,0')
        target=directory/('background_%d.rou.xml'%index)
        route_tree.write(str(target),encoding='utf-8',xml_declaration=True)
        result.append(str(target))
    routes.set('value',','.join(result))
    for tag in ('net-file','additional-files'):
        item=root.find('./input/'+tag)
        if item is not None:
            item.set('value',','.join(str((cfg_file.parent/name.strip()).resolve())
                                     for name in item.get('value').split(',')))
    # Use the exact network validated against the curriculum, even when the
    # portable .sumocfg still points at an older relative map location.
    if net_file is not None:
        root.find('./input/net-file').set('value',str(Path(net_file).resolve()))
    target=directory/'background.sumocfg'
    tree.write(str(target),encoding='utf-8',xml_declaration=True)
    return target

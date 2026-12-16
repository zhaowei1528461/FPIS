"""Prefer matching SUMO tools; handle the recognized older moveToXY wire form."""
import logging
import os
from pathlib import Path
import sys
import weakref

_legacy_move_to_xy=False
_legacy_connections=weakref.WeakSet()


def load_sumo_tools():
    if os.environ.get('SUMO_HOME'):
        tools=Path(os.environ['SUMO_HOME']).expanduser()/'tools'
        if (tools/'traci/__init__.py').is_file() and (tools/'sumolib/__init__.py').is_file():
            location=str(tools.resolve())
            sys.path[:]=[p for p in sys.path if os.path.normcase(os.path.abspath(p or '.'))!=os.path.normcase(location)]
            sys.path.insert(0,location)
    import sumolib
    import traci
    return sumolib,traci


def move_to_xy(client,vehicle_id,x,y,angle):
    """Retain keepRoute=2; retry only the known old-server arity rejection.

    New clients send a seventh matchThreshold value even when the caller
    omits it. Older servers only accept five or six compound values. The
    six-value command is valid on both; no simulation step occurs in between.
    """
    connection=getattr(client.vehicle,'_connection',None)
    sender=getattr(client.vehicle,'_setCmd',None)
    if connection is not None and connection in _legacy_connections:
        sender(client.constants.MOVE_TO_XY,vehicle_id,'tsidddb',6,'',0,x,y,angle,2)
        return
    try:
        client.vehicle.moveToXY(vehicle_id,'',0,x,y,angle=angle,keepRoute=2)
    except client.exceptions.TraCIException as error:
        message=str(error)
        if ('MoveToXY vehicle should obtain:' not in message or
            'keepRouteFlag' not in message or 'matchThreshold' in message):
            raise
        if sender is None:
            raise RuntimeError('TraCI/SUMO versions do not match; load the SUMO installation tools directory first') from error
        sender(client.constants.MOVE_TO_XY,vehicle_id,'tsidddb',6,'',0,x,y,angle,2)
        if connection is not None:
            _legacy_connections.add(connection)
        global _legacy_move_to_xy
        if not _legacy_move_to_xy:
            logging.warning('SUMO rejected the newer moveToXY payload; using the legacy six-value payload. Check the printed SUMO binary and TraCI module paths.')
            _legacy_move_to_xy=True

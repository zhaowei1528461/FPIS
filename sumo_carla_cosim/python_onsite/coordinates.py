"""Resolve a user-specified XY spawn without silently replacing it by a snap."""
import math


def resolve_spawn_xy(route):
    first=route['points'][0]
    request=route.get('request',{})
    start=request.get('start',{})
    frame=start.get('frame',request.get('input_frame','map'))
    if frame not in ('carla','map'):
        raise ValueError('Spawn frame must be carla or map')
    if 'x' in start and 'y' in start:
        x,y=float(start['x']),float(start['y'])
        if frame=='map':
            y=-y
        source='request_xy'
    else:
        x,y=float(first['x']),-float(first['y'])
        source='route_centerline'
    yaw=-math.degrees(float(first['yaw']))
    if start.get('yaw') is not None:
        yaw=float(start['yaw']) if frame=='carla' else -math.degrees(float(start['yaw']))
    if not all(math.isfinite(value) for value in (x,y,yaw)):
        raise ValueError('Spawn XY/yaw must be finite')
    return dict(x=x,y=y,yaw_deg=yaw,source=source,input_frame=frame,
                centerline_distance_m=math.hypot(x-first['x'],y+first['y']))

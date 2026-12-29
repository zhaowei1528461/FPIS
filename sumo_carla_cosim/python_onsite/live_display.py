"""Optional loopback browser dashboard and CARLA debug overlays."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.parse import urlsplit
import webbrowser

from .telemetry import TelemetryBuffer,selected_plan
from .road_map import build_road_map


class LiveDashboard:
    def __init__(self,port=8765,open_browser=True,map_data=None):
        self.buffer=TelemetryBuffer();self.open_browser=open_browser;self.thread=None
        buffer=self.buffer
        html=(Path(__file__).with_name('dashboard.html')).read_bytes()
        road_map=json.dumps(build_road_map(map_data),allow_nan=False).encode('utf-8')
        self.road_map_json=road_map
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path=urlsplit(self.path).path
                if path=='/':data,kind=html,'text/html; charset=utf-8'
                elif path=='/api/map':data,kind=road_map,'application/json; charset=utf-8'
                elif path in ('/api/state','/api/route'):
                    value=buffer.state() if path=='/api/state' else buffer.route()
                    data=json.dumps(value,allow_nan=False).encode('utf-8');kind='application/json; charset=utf-8'
                else:
                    self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',kind)
                self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)))
                self.end_headers()
                try:self.wfile.write(data)
                except (BrokenPipeError,ConnectionResetError):pass
            def do_POST(self):self.send_error(405,'Display endpoints are read-only')
            def log_message(self,*args):pass
        self.server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
        self.server.daemon_threads=True
        self.url='http://127.0.0.1:%d/'%self.server.server_address[1]

    def start(self):
        if self.thread is None:
            self.thread=threading.Thread(target=lambda:self.server.serve_forever(poll_interval=.1),daemon=True)
            self.thread.start();print('[DASHBOARD] '+self.url,flush=True)
            if self.open_browser:
                try:webbrowser.open(self.url,new=2)
                except webbrowser.Error:pass
        return self

    def close(self):
        if self.thread is not None:self.server.shutdown()
        self.server.server_close()
        if self.thread is not None:self.thread.join(timeout=2)

    def record_route(self, directory):
        """Persist the exact display map once and one reference path per reset."""
        path=Path(directory)/'dashboard_map.json'
        if not path.exists():
            temporary=path.with_suffix('.tmp')
            temporary.write_bytes(self.road_map_json)
            temporary.replace(path)
        route=self.buffer.route()
        (path.parent/f"dashboard_route_{route['route_id']}.json").write_text(
            json.dumps(route,allow_nan=False),encoding='utf8')

    def replay_frame(self):
        """Replay stores one pose per step, without duplicating history or risk diagnostics."""
        with self.buffer.lock:
            frame=dict(self.buffer.current,metadata=self.buffer.metadata,route_id=self.buffer.route_id,
                       episode_id=self.buffer.episode_id,status=self.buffer.status)
        frame['trajectory_risk']=dict(horizon_s=frame['trajectory_risk']['horizon_s'])
        # Only presentation data is sampled. Do not modify the live telemetry.
        def curve(points):
            if len(points)>32:
                points=[points[round(i*(len(points)-1)/31)] for i in range(32)]
            return [[round(x,3),round(y,3)] for x,y in points]
        for key in ('tracking','planned'):
            frame[key]=curve(frame[key])
        frame['obstacle_predictions']=[dict(id=p['id'],points=curve(p['points']))
                                       for p in frame['obstacle_predictions']]
        return frame

    def __enter__(self):return self.start()
    def __exit__(self,*args):self.close()


class CarlaOverlay:
    def __init__(self,world,carla,route,ground_z=0):
        self.world,self.carla,self.route,self.ground_z=world,carla,route,ground_z
        self.last_global=self.last_local=-float('inf')

    def curve(self,points,rgb,thickness,lifetime,height,max_points=220):
        if len(points)>max_points:
            points=[points[round(i*(len(points)-1)/(max_points-1))] for i in range(max_points)]
        for a,b in zip(points,points[1:]):
            self.world.debug.draw_line(
                self.carla.Location(a['x'],-a['y'],a.get('z',self.ground_z)+height),
                self.carla.Location(b['x'],-b['y'],b.get('z',self.ground_z)+height),
                color=self.carla.Color(*rgb),thickness=thickness,life_time=lifetime,persistent_lines=False)

    def draw(self,time_s,ego,decision,controller,wheels):
        if time_s-self.last_global>=1:
            self.curve(self.route['points'],(40,160,255),.06,1.2,.2)
            self.last_global=time_s
        if time_s-self.last_local<.2-1e-6:return
        self.last_local=time_s
        planned=selected_plan(controller,decision)
        self.curve(decision.path if planned else [],(180,130,255),.025,.31,.3,max_points=40)
        self.curve(planned,(255,160,0),.09,.31,.4,max_points=40)
        def angle(key):
            value=wheels.get(key)
            return 'N/A' if value is None else '%+.1f'%value
        message='cmd(front,left+): %+.1f deg | CARLA steer: %+.3f\nFL/FR physics(raw): %s / %s deg\nv: %.2f / %.2f m/s'%(
            decision.steer_deg,decision.steer,angle('front_left_physics_deg'),angle('front_right_physics_deg'),
            ego.vx,decision.target_speed)
        self.world.debug.draw_string(self.carla.Location(ego.x,-ego.y,self.ground_z+2),message,
            draw_shadow=True,color=self.carla.Color(255,255,255),life_time=.31,persistent_lines=False)

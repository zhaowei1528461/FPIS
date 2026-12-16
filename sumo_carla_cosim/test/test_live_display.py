import json
from pathlib import Path
import sys
import types
import unittest
from urllib.request import urlopen,Request
from urllib.error import HTTPError

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def route():
    return dict(coordinate_frame=dict(name='map'),points=[dict(x=i*.5,y=2,z=0,
        yaw=0,kappa=0,s=i*.5,lane_width=4) for i in range(101)])


class LiveDisplayTests(unittest.TestCase):
    def snapshot(self):
        from python_onsite import OnsiteController,EgoState
        from python_onsite.telemetry import build_snapshot
        controller=OnsiteController();controller.reset(route(),1)
        ego=EgoState(0,2,0,0);decision=controller.step(ego,[],.1)
        return build_snapshot(controller,ego,[],decision,0),controller,decision

    def test_frame_conversion_and_selected_plan_are_not_driven_history(self):
        snapshot,controller,decision=self.snapshot()
        self.assertEqual(snapshot['ego']['y'],-2)
        self.assertGreater(len(snapshot['planned']),2)
        self.assertAlmostEqual(snapshot['planned'][0][1],-2)
        self.assertNotEqual(snapshot['planned'],snapshot['tracking'])
        self.assertIsNone(snapshot['steering']['front_left_physics_deg'])
        decision.emergency=True
        from python_onsite.telemetry import build_snapshot
        invalid=build_snapshot(controller,types.SimpleNamespace(x=0,y=2,yaw=0,vx=0),[],decision,.1)
        self.assertEqual(invalid['planned'],[])
        self.assertEqual(invalid['tracking'],[])

    def test_buffers_are_bounded_and_episode_reset_clears_everything(self):
        from python_onsite.telemetry import TelemetryBuffer
        buffer=TelemetryBuffer(history_limit=3,trail_limit=4)
        buffer.reset(route(),1,dict(scene_id=1))
        snapshot,_,_=self.snapshot()
        for i in range(8):
            snapshot['time_s']=i*.1;buffer.update(snapshot)
        state=buffer.state()
        self.assertEqual(len(state['history']),3)
        self.assertEqual(len(state['trail']),4)
        self.assertEqual(buffer.route()['points'][0],[0,-2])
        old=state['route_id'];buffer.reset(route(),2,dict(scene_id=2))
        self.assertEqual(buffer.state()['history'],[])
        self.assertEqual(buffer.state()['trail'],[])
        self.assertNotEqual(buffer.state()['route_id'],old)
        self.assertEqual(buffer.state()['metadata']['scene_id'],2)
        buffer.update(snapshot);buffer.finish('collision')
        self.assertEqual(buffer.state()['planned'],[])
        self.assertEqual(buffer.state()['tracking'],[])

    def test_physical_wheel_angle_is_raw_measured_and_missing_is_not_zero(self):
        from python_onsite.telemetry import read_wheel_angles
        carla=types.SimpleNamespace(VehicleWheelLocation=types.SimpleNamespace(FL_Wheel=0,FR_Wheel=1))
        actor=types.SimpleNamespace(get_wheel_steer_angle=lambda wheel:(-7.,-6.)[wheel])
        angles=read_wheel_angles(actor,carla)
        self.assertEqual(angles,dict(front_left_physics_deg=-7,front_right_physics_deg=-6))
        missing=read_wheel_angles(object(),carla)
        self.assertIsNone(missing['front_left_physics_deg'])

    def test_high_rate_simulation_still_keeps_thirty_seconds_of_history(self):
        from python_onsite.telemetry import TelemetryBuffer
        buffer=TelemetryBuffer();buffer.reset(route(),1)
        snapshot,_,_=self.snapshot()
        for i in range(4000):
            snapshot['time_s']=i*.01;buffer.update(snapshot)
        history=buffer.state()['history']
        self.assertLessEqual(len(history),600)
        self.assertGreater(history[-1]['time_s']-history[0]['time_s'],29.5)

    def test_http_endpoints_are_read_only_and_do_not_serve_files(self):
        from python_onsite.live_display import LiveDashboard
        with LiveDashboard(port=0,open_browser=False) as dashboard:
            dashboard.buffer.reset(route(),1)
            snapshot,_,_=self.snapshot();dashboard.buffer.update(snapshot)
            with urlopen(dashboard.url+'api/state',timeout=2) as response:
                state=json.load(response)
            self.assertEqual(state['coordinate_frame'],'carla')
            with urlopen(dashboard.url+'api/route',timeout=2) as response:
                self.assertEqual(json.load(response)['points'][0],[0,-2])
            with urlopen(dashboard.url,timeout=2) as response:
                self.assertIn('全局路径',response.read().decode('utf-8'))
            with self.assertRaises(HTTPError) as error:urlopen(dashboard.url+'../../README.md',timeout=2)
            self.assertEqual(error.exception.code,404)
            error.exception.close()
            with self.assertRaises(HTTPError) as error:urlopen(Request(dashboard.url+'api/state',data=b'{}'),timeout=2)
            error.exception.close()

    def test_offline_callback_receives_current_decision_without_changing_motion(self):
        from python_onsite import OnsiteController
        from python_onsite.simulation import offline_episode
        seen=[]
        controller=OnsiteController();controller.reset(route(),1)
        observed=offline_episode(controller,route(),steps=2,observer=lambda *args:seen.append(args))
        controller=OnsiteController();controller.reset(route(),1)
        original=offline_episode(controller,route(),steps=2)
        self.assertEqual(len(seen),2)
        self.assertAlmostEqual(seen[1][-1],.1)
        self.assertEqual([r['x'] for r in observed['trace']],[r['x'] for r in original['trace']])

    def test_overlay_uses_carla_xy_and_short_lived_latest_paths(self):
        from python_onsite.live_display import CarlaOverlay
        class Location:
            def __init__(self,x=0,y=0,z=0):self.x,self.y,self.z=x,y,z
        lines=[];strings=[]
        world=types.SimpleNamespace(debug=types.SimpleNamespace(
            draw_line=lambda a,b,**kwargs:lines.append((a,b,kwargs)),
            draw_string=lambda point,message,**kwargs:strings.append(message)))
        carla=types.SimpleNamespace(Location=Location,Color=lambda *rgb:rgb)
        overlay=CarlaOverlay(world,carla,route())
        snapshot,controller,decision=self.snapshot()
        overlay.draw(0,types.SimpleNamespace(x=0,y=2,yaw=0,vx=0),decision,controller,{})
        self.assertTrue(lines)
        self.assertEqual(lines[0][0].y,-2)
        local=[entry for entry in lines if entry[2]['color']==(255,160,0)]
        self.assertTrue(local)
        self.assertTrue(all(entry[2]['life_time']<.5 for entry in local))
        self.assertIn('cmd',strings[0])
        lines.clear()
        overlay.draw(.27,types.SimpleNamespace(x=0,y=2,yaw=0,vx=0),decision,controller,{})
        self.assertGreaterEqual(local[0][2]['life_time'],.27)

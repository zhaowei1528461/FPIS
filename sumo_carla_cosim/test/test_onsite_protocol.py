import math
from pathlib import Path
import socket
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


class ProtocolTests(unittest.TestCase):
    def test_route_preserves_more_than_101_points_and_geometric_fields(self):
        from python_onsite.protocol import route_array,parse_route_array
        points=[dict(x=i*.5,y=2,z=0,yaw=.2,kappa=.01,s=i*.5,lane_width=4)
                for i in range(532)]
        decoded=parse_route_array(route_array(123,dict(points=points)))
        self.assertEqual(decoded['episode_id'],123)
        self.assertEqual(len(decoded['points']),532)
        self.assertAlmostEqual(decoded['points'][100]['kappa'],.01)

    def test_incomplete_route_and_nonfinite_state_are_rejected(self):
        from python_onsite.protocol import parse_route_array,parse_state_array
        with self.assertRaises(ValueError):
            parse_route_array([1,10,3,0,0])
        with self.assertRaises(ValueError):
            parse_state_array([1,10,0,0,float('nan'),0,0,0,0,0,0,0,4,0,0])

    def test_reflected_pose_and_body_velocity(self):
        from python_onsite.protocol import state_from_carla_values
        state=state_from_carla_values(7,2,1.0,dict(x=10,y=20,yaw_deg=90,
             vx=0,vy=3,vz=0,ax=0,ay=1,yaw_rate_deg=10),4,0,0)
        self.assertAlmostEqual(state['y'],-20)
        self.assertAlmostEqual(state['yaw'],-math.pi/2)
        self.assertAlmostEqual(state['vx'],3)
        self.assertAlmostEqual(state['vy'],0,places=7)
        self.assertAlmostEqual(state['yaw_rate'],-math.radians(10))

    def test_old_episode_and_step_controls_are_never_applied(self):
        from python_onsite.protocol import ControlGate
        gate=ControlGate()
        gate.begin_episode(7)
        gate.expect(0)
        command=dict(episode_id=6,step_id=0,steer_deg=0,target_speed=4,brake_bar=0,
                     mode=10,no_solution=0,emergency=0,goal=0,station=0,lateral=0)
        self.assertFalse(gate.accept(command))
        command['episode_id']=7
        self.assertTrue(gate.accept(command))
        gate.begin_episode(8)
        gate.expect(0)
        self.assertFalse(gate.accept(command))
        command.update(episode_id=8,step_id=1)
        self.assertFalse(gate.accept(command))

    def test_brake_overrides_throttle_and_left_turn_flips_for_carla(self):
        from python_onsite.protocol import VehicleControlMapper
        mapper=VehicleControlMapper(max_steer_deg=40)
        command=dict(steer_deg=20,target_speed=5,brake_bar=10,mode=10,
                     no_solution=0,emergency=0,goal=0)
        result=mapper.convert(command,speed=0,dt=.1)
        self.assertAlmostEqual(result['steer'],-.5)
        self.assertEqual(result['throttle'],0)
        self.assertAlmostEqual(result['brake'],.4)

    def test_temporary_sumo_input_removes_only_automatic_ego(self):
        from python_onsite.sumo_inputs import prepare_background_config
        import xml.etree.ElementTree as ET
        package=Path(__file__).resolve().parents[1]
        original=package.parent/'nanhu_map/nanhu.sumocfg'
        with tempfile.TemporaryDirectory() as directory:
            result=prepare_background_config(original,Path(directory))
            config=ET.parse(result).getroot()
            routes=ET.parse(config.find('.//route-files').get('value')).getroot()
            self.assertFalse(any(v.get('id')=='Auto' for v in routes.findall('vehicle')))
            self.assertEqual(len(routes.findall('flow')),5)
            self.assertTrue(Path(config.find('.//net-file').get('value')).is_file())

import copy
import math
from pathlib import Path
import sys
import types
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from python_onsite.models import EgoState,Obstacle,Decision,PlannerConfig
from python_onsite.trajectory import TrajectoryPoint


def lane(key,xy,width=4):
    from global_planner.xodr import Lane
    stations=[0.]
    for a,b in zip(xy,xy[1:]):stations.append(stations[-1]+math.hypot(b[0]-a[0],b[1]-a[1]))
    return Lane(key,key,0,-1,1,0,stations[-1],
        [(x,y,0,s,width) for (x,y),s in zip(xy,stations)],stations,None,'-1')


def road(*lanes,**successors):
    return types.SimpleNamespace(lanes={l.key:l for l in lanes},
        successors={l.key:set(successors.get(l.key,[])) for l in lanes})


def timed_controller(path,speed=4):
    points=[TrajectoryPoint(i*.1,speed*i*.1,speed,0,0,99,0,0) for i in range(51)]
    return types.SimpleNamespace(previous_trajectory=points,config=PlannerConfig(),carla_max_steer=40),Decision(1,0,path=path)


class TrajectoryRiskTests(unittest.TestCase):
    def settings(self,**values):
        from python_onsite.rl_config import RiskConfig
        return RiskConfig(**values)

    def predict(self,obstacle,map_data=None,times=None,**settings):
        from python_onsite.risk_prediction import MapCtraPredictor
        return MapCtraPredictor(map_data,self.settings(**settings)).predict(
            obstacle,np.arange(1,16)*.1 if times is None else times)

    def test_ctra_turn_acceleration_stop_and_near_zero_stability(self):
        from python_onsite.risk_prediction import ctra_pose
        x,y,h,v=ctra_pose(0,0,0,2,0,.5,2)
        self.assertAlmostEqual(x,4*math.sin(1));self.assertAlmostEqual(y,4*(1-math.cos(1)))
        self.assertEqual(ctra_pose(0,0,0,2,-2,.5,3),ctra_pose(0,0,0,2,-2,.5,1))
        for omega in (0,1e-10,-1e-10):
            x,y,_,v=ctra_pose(0,0,0,2,1,omega,2)
            self.assertAlmostEqual(x,6,places=7);self.assertAlmostEqual(y,0,places=7)
            self.assertEqual(v,4)

    def test_free_ctra_has_future_only_grid_and_retains_unmatched_actor(self):
        ob=Obstacle(7,0,0,0,2,4.5,1.8,acceleration=1,yaw_rate=.2)
        prediction,details=self.predict(ob)
        self.assertEqual(prediction['pos_list'].shape,(15,2))
        self.assertGreater(prediction['pos_list'][0,0],0)
        self.assertAlmostEqual(prediction['v_list'][-1],3.5)
        self.assertEqual(details['fallback_reason'],'map_unmatched')

    def test_straight_lane_retains_offset_and_does_not_snap_to_adjacent_lane(self):
        a=lane('a',[(i,0) for i in range(31)])
        nearby=lane('b',[(i,1.5) for i in range(31)])
        ob=Obstacle(1,2,.8,0,4,4.5,1.8)
        prediction,details=self.predict(ob,road(a,nearby))
        np.testing.assert_allclose(prediction['pos_list'][:,1],.8)
        self.assertEqual(details['lane_sequence'],['b'])
        self.assertEqual(details['fallback_reason'],'')
        self.assertAlmostEqual(prediction['pos_list'][0,0],2.4)

    def test_curved_map_constrains_straight_ctra_to_drivable_corridor(self):
        circle=lane('curve',[(20*math.sin(i*.01),20*(1-math.cos(i*.01))) for i in range(101)])
        ob=Obstacle(1,0,0,0,6,4.5,1.8)
        prediction,details=self.predict(ob,road(circle))
        x,y=prediction['pos_list'][-1]
        self.assertLess(abs(math.hypot(x,y-20)-20),1.11)
        self.assertGreater(y,.8)
        self.assertEqual(details['lane_sequence'],['curve'])

    def test_connected_fork_uses_turn_trend_and_stable_ties(self):
        start=lane('start',[(i,0) for i in range(11)])
        straight=lane('straight',[(10+i,0) for i in range(11)])
        left=lane('left',[(10+5*math.sin(i*.1),5*(1-math.cos(i*.1))) for i in range(17)])
        model=road(start,straight,left,start=['straight','left'])
        _,turn=self.predict(Obstacle(1,8,0,0,5,4.5,1.8,yaw_rate=1),model)
        _,forward=self.predict(Obstacle(1,8,0,0,5,4.5,1.8),model)
        self.assertEqual(turn['lane_sequence'][:2],['start','left'])
        self.assertEqual(forward['lane_sequence'][:2],['start','straight'])

    def test_map_end_falls_back_continuously_and_never_clamps_or_drops(self):
        model=road(lane('short',[(0,0),(2,0)]))
        prediction,details=self.predict(Obstacle(1,1,0,0,4,4.5,1.8),model)
        np.testing.assert_allclose(prediction['pos_list'][:,0],1+4*np.arange(1,16)*.1)
        self.assertEqual(details['fallback_reason'],'map_end')
        self.assertGreater(prediction['pos_list'][-1,0],2)

    def test_short_map_spike_that_returns_to_same_point_has_no_zero_length_segment(self):
        model=road(lane('spike',[(0,0),(1,0),(1.1,0),(1,0)]))
        prediction,details=self.predict(Obstacle(1,.2,0,0,1,4.5,1.8),model)
        self.assertTrue(np.isfinite(prediction['pos_list']).all())
        self.assertGreater(prediction['pos_list'][-1,0],1.)

    def test_map_offset_is_continuous_across_polyline_vertices(self):
        curve=lane('curve',[(20*math.sin(i*.025),20*(1-math.cos(i*.025))) for i in range(61)])
        model=road(curve)
        ob=Obstacle(1,0,.8,.0125,5,4.5,1.8)
        when=(curve.stations[1]-.8*math.sin(.0125))/5
        prediction,_=self.predict(ob,model,times=[when-1e-6,when,when+1e-6])
        self.assertLess(np.linalg.norm(prediction['pos_list'][-1]-prediction['pos_list'][0]),1e-3)
        self.assertLess(prediction['v_list'].max(),10)

    def test_ego_bbox_center_is_continuous_through_spatial_path_knots(self):
        from python_onsite.risk_prediction import ego_prediction
        path=[dict(s=0,x=0,y=0,yaw=0),dict(s=1,x=1,y=0,yaw=.2),dict(s=2,x=2,y=1,yaw=.8)]
        controller,decision=timed_controller(path)
        prediction,_=ego_prediction(controller,decision,EgoState(0,0,0,4,center_offset_x=1),[.25-1e-6,.25,.25+1e-6])
        self.assertLess(np.linalg.norm(prediction['pos_list'][-1]-prediction['pos_list'][0]),1e-3)
        self.assertLess(prediction['v_list'].max(),20)

    def test_opposite_lane_is_rejected_and_nonfinite_actor_is_attributed(self):
        reverse=lane('reverse',[(10,0),(0,0)])
        _,details=self.predict(Obstacle(8,5,0,0,4,4.5,1.8),road(reverse))
        self.assertEqual(details['fallback_reason'],'map_unmatched')
        with self.assertRaisesRegex(ValueError,'8'):
            self.predict(Obstacle(8,0,0,0,4,4.5,1.8,yaw_rate=float('nan')))

    def test_ego_uses_station_timing_actual_spatial_path_and_geometry_speed(self):
        from python_onsite.risk_prediction import ego_prediction
        path=[dict(s=i,x=i,y=2*i,yaw=math.atan2(2,1)) for i in range(21)]
        controller,decision=timed_controller(path)
        prediction,details=ego_prediction(controller,decision,EgoState(0,0,math.atan2(2,1),4),[.5,1,1.5])
        np.testing.assert_allclose(prediction['pos_list'],[[2,4],[4,8],[6,12]])
        np.testing.assert_allclose(prediction['v_list'],4*math.sqrt(5))
        self.assertEqual(details['ego_source'],'tracking_path')
        decision.tracking_fallback=True
        _,details=ego_prediction(controller,decision,EgoState(0,0,0,4),[.5,1,1.5])
        self.assertEqual(details['ego_source'],'cached_tracking_path')

    def test_ego_path_end_tangent_extrapolation_and_bbox_center(self):
        from python_onsite.risk_prediction import ego_prediction
        path=[dict(s=0,x=0,y=0,yaw=0),dict(s=1,x=1,y=0,yaw=0)]
        controller,decision=timed_controller(path)
        ego=EgoState(0,0,0,4,center_offset_x=1,center_offset_y=.2)
        prediction,details=ego_prediction(controller,decision,ego,[.5,1,1.5])
        np.testing.assert_allclose(prediction['pos_list'],[[3,.2],[5,.2],[7,.2]])
        self.assertTrue(details['ego_extrapolated'])

    def test_tracking_failure_predicts_held_control_without_mutating_plan(self):
        from python_onsite.risk_prediction import ego_prediction
        controller,decision=timed_controller([])
        decision.tracking_failed=True;decision.steer=-.5
        before=copy.deepcopy(controller.previous_trajectory)
        prediction,details=ego_prediction(controller,decision,EgoState(0,0,0,4),[.5,1,1.5])
        self.assertEqual(details['ego_source'],'control_hold')
        self.assertGreater(prediction['pos_list'][-1,1],1)
        self.assertEqual(controller.previous_trajectory,before)

    def test_crossing_arrival_time_risk_and_empty_scene_zero(self):
        from python_onsite.trajectory_risk import TrajectoryRisk
        from python_onsite.simulation_session import SimulationFrame
        controller,decision=timed_controller([dict(s=i,x=i,y=0,yaw=0) for i in range(21)])
        risk=TrajectoryRisk(self.settings(),.5,None)
        frame=SimulationFrame(EgoState(0,0,0,4),[],42,4.2)
        self.assertEqual(risk.compute(controller,decision,frame)['raw_risk'],0)
        frame.obstacles=[Obstacle(2,4,-4,math.pi/2,4,4.5,1.8)]
        simultaneous=risk.compute(controller,decision,frame)
        frame.obstacles=[Obstacle(2,4,-20,math.pi/2,4,4.5,1.8)]
        later=risk.compute(controller,decision,frame)
        self.assertGreater(simultaneous['raw_risk'],later['raw_risk'])
        self.assertGreater(simultaneous['weighted_risk'],0)
        self.assertEqual(simultaneous['source_frame'],42)

    def test_configuration_rejects_nonintegral_grid_and_overlong_horizon(self):
        from python_onsite.rl_config import load_config
        from python_onsite.trajectory_risk import TrajectoryRisk
        config=load_config(dict(risk=dict(horizon_s=1.2,dt_s=.2)))
        self.assertEqual(config.risk.horizon_s,1.2)
        for values in (dict(dt_s=0),dict(horizon_s=1.25,dt_s=.1),dict(heading_weight_m=float('nan'))):
            with self.assertRaises(ValueError):load_config(dict(risk=values))
        with self.assertRaises(ValueError):TrajectoryRisk(self.settings(horizon_s=6),.5,None,planner_horizon=5)

    def test_real_nanhu_lane_digitization_has_bounded_prediction_speed(self):
        from global_planner import GlobalPlanner
        from python_onsite.risk_prediction import MapCtraPredictor
        model=GlobalPlanner(Path(__file__).resolve().parents[2]/'nanhu_map/carla_huandao_map1.xodr').map
        original={key:tuple(l.samples) for key,l in model.lanes.items()}
        predictor=MapCtraPredictor(model,self.settings())
        for key,fraction in [(key,fraction) for key in model.lanes for fraction in (.1,.9)]:
            l=model.lanes[key];station=l.length*fraction
            p=l.at(station);a=l.at(station-.05);b=l.at(station+.05)
            h=math.atan2(b[1]-a[1],b[0]-a[0])
            ob=Obstacle(1,p[0]-.4*math.sin(h),p[1]+.4*math.cos(h),h,5,4.5,1.8)
            prediction,_=predictor.predict(ob,np.arange(1,16)*.1)
            self.assertLess(prediction['v_list'].max(),12,key)
        self.assertEqual(original,{key:tuple(l.samples) for key,l in model.lanes.items()})

    def test_map_braking_freezes_position_orientation_and_speed_after_stop(self):
        model=road(lane('straight',[(i,0) for i in range(51)]))
        ob=Obstacle(1,0,0,.7,4,4.5,1.8,acceleration=-8)
        prediction,_=self.predict(ob,model,times=[.5,.75,1.,1.5])
        np.testing.assert_allclose(prediction['pos_list'],np.repeat(prediction['pos_list'][:1],4,axis=0))
        np.testing.assert_allclose(prediction['orientation_list'],prediction['orientation_list'][0])
        np.testing.assert_array_equal(prediction['v_list'],0.)

    def test_tiny_negative_acceleration_does_not_evaluate_remote_stop_time(self):
        model=road(lane('straight',[(i,0) for i in range(51)]))
        for acceleration in (-1e-12,-1e-14):
            prediction,_=self.predict(Obstacle(1,0,0,0,4,4.5,1.8,acceleration=acceleration),model)
            np.testing.assert_allclose(prediction['v_list'],4.,atol=1e-6)

    def test_ego_stopped_on_curve_keeps_its_last_path_heading_and_bbox_center(self):
        from python_onsite.risk_prediction import ego_prediction
        path=[dict(s=i*.1,x=math.sin(i*.1),y=1-math.cos(i*.1),yaw=i*.1) for i in range(21)]
        controller,decision=timed_controller(path)
        controller.previous_trajectory=[TrajectoryPoint(i*.1,min(i*.1,.5),1 if i<5 else 0,0,0,0,0,0) for i in range(51)]
        prediction,_=ego_prediction(controller,decision,EgoState(0,0,0,1,center_offset_x=1),[.75,1.,1.5])
        np.testing.assert_allclose(prediction['orientation_list'],.5,atol=.001)
        np.testing.assert_allclose(prediction['pos_list'],np.repeat(prediction['pos_list'][:1],3,axis=0))
        np.testing.assert_array_equal(prediction['v_list'],0.)

    def test_empty_tracking_path_at_reference_end_uses_endpoint_tangent(self):
        from python_onsite import OnsiteController
        from python_onsite.risk_prediction import ego_prediction
        route=dict(coordinate_frame=dict(name='map'),points=[dict(x=i,y=0,z=0,s=i,yaw=0,kappa=0,lane_width=4) for i in range(11)])
        controller=OnsiteController(terminal_speed_control=True);controller.reset(route)
        ego=EgoState(10,0,0,3)
        decision=controller.step(ego,[],.1,dict(target_speed=3))
        self.assertEqual(decision.path,[]);self.assertFalse(decision.tracking_failed)
        prediction,details=ego_prediction(controller,decision,ego,[.5,1,1.5])
        self.assertGreater(prediction['pos_list'][-1,0],10)
        self.assertEqual(details['ego_source'],'endpoint_tangent')


if __name__=='__main__':unittest.main()

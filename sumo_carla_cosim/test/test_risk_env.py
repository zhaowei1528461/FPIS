import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from urllib.request import urlopen
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from python_onsite.models import EgoState,Obstacle
from python_onsite.simulation_session import SimulationFrame
from python_onsite.rl_config import load_config
from python_onsite.rl_features import reward_and_cost


def straight():
    return dict(coordinate_frame=dict(name='map'),points=[dict(x=i*.5,y=0,z=0,
        yaw=0,kappa=0,s=i*.5,lane_width=4) for i in range(201)])


class Session:
    max_steer=40
    collision=False;on_driving_lane=True
    def __init__(self,*args):self.frame=10;self.calls=[];self.closed=False
    def reset(self,*args):return self.sample()
    def sample(self):
        step=self.frame-10
        return SimulationFrame(EgoState(.4*step,0,0,4),
            [Obstacle(2,4,-4+.4*step,math.pi/2,4,4.5,1.8)],self.frame,self.frame*.1,
            collision=self.collision,on_driving_lane=self.on_driving_lane)
    def advance(self,decision):self.calls.append(decision);self.frame+=1;return self.sample()
    def close(self):self.closed=True


class RiskEnvTests(unittest.TestCase):
    def env(self,session=Session,**values):
        from python_onsite.rl_env import NanhuCosimEnv
        config=dict(backend='bicycle',dashboard=False,log_dir=None)
        config.update(values)
        env=NanhuCosimEnv(config,session_factory=session);env._plan=lambda request:straight()
        return env

    def test_prediction_precedes_advance_and_repeat_sums_actual_tick_costs(self):
        with self.env(action_repeat=3) as env:
            env.reset();frames=[]
            def compute(controller,decision,frame,*,predictions_out=None):
                self.assertEqual(frame.frame,env._session.frame)
                self.assertEqual(len(env._session.calls),len(frames))
                frames.append(frame.frame)
                return dict(raw_risk=.4,weighted_risk=.2,source_frame=frame.frame)
            with patch.object(env._risk,'compute',side_effect=compute):
                _,_,_,_,info=env.step([1.])
            self.assertEqual(frames,[10,11,12]);self.assertEqual(info['frame'],13)
            self.assertAlmostEqual(info['cost'],.6)
            self.assertEqual(info['trajectory_risk']['source_frame'],12)
            self.assertEqual(info['trajectory_risk']['executed_ticks'],3)
            self.assertAlmostEqual(info['trajectory_risk']['weighted_risk_sum'],.6)

    def test_dashboard_draws_the_same_vehicle_predictions_used_for_risk(self):
        with self.env(dashboard=True,dashboard_port=0,open_browser=False,max_steps=2) as env:
            env.reset()
            def display_state():
                with urlopen(env._dashboard.url+'api/state',timeout=2) as response:
                    return json.load(response)

            self.assertEqual(display_state()['obstacle_predictions'],[])
            evaluator=env._risk.evaluator
            with patch.object(evaluator,'total_costs',wraps=evaluator.total_costs) as evaluate:
                _,_,_,_,info=env.step([1.])
            predictions=evaluate.call_args.args[1]
            state=display_state()
            self.assertEqual(state['coordinate_frame'],'carla')
            self.assertEqual(state['planning_frame'],10)
            self.assertEqual(state['transition_frame'],11)
            self.assertEqual(state['trajectory_risk']['source_frame'],state['planning_frame'])
            self.assertEqual(len(predictions),1)
            self.assertEqual(state['obstacle_predictions'][0]['id'],predictions[0]['id'])
            np.testing.assert_array_equal(state['obstacle_predictions'][0]['points'],
                predictions[0]['pos_list']*np.array([1.,-1.]))
            self.assertNotIn('obstacle_predictions',info['trajectory_risk'])

            _,_,_,truncated,_=env.step([1.])
            self.assertTrue(truncated)
            self.assertEqual(display_state()['obstacle_predictions'],[])

    def test_dashboard_reports_only_the_current_ppo_vehicle(self):
        class Adversary:
            targets=iter((2,None,2))
            def before_step(self,frame,session):return next(self.targets)
            def after_step(self,frame,session,done):pass

        with self.env(dashboard=True,dashboard_port=0,max_steps=3) as env:
            env.background_adversary=Adversary()
            env.reset()

            def actor():
                with urlopen(env._dashboard.url+'api/state',timeout=2) as response:
                    return json.load(response).get('ppo_controlled_actor_id')

            self.assertIsNone(actor())
            for expected in (2,None,2):
                env.step([1.])
                self.assertEqual(actor(),expected)
            env.background_adversary=None
            env.reset()
            self.assertIsNone(actor())

    def test_actual_collision_and_offroad_override_predicted_risk(self):
        for reason in ('collision','offroad'):
            class Outcome(Session):
                def advance(self,decision):
                    frame=super().advance(decision)
                    frame.collision=reason=='collision';frame.on_driving_lane=reason!='offroad'
                    return frame
            with self.env(session=Outcome) as env:
                env.reset();_,_,terminal,_,info=env.step([1.])
                self.assertTrue(terminal);self.assertEqual(info['reason'],reason)
                self.assertEqual(info['cost'],1.)

    def test_risk_weight_changes_only_cost_and_all_perceived_npcs_are_used(self):
        class Many(Session):
            def sample(self):
                frame=super().sample()
                frame.obstacles.extend(Obstacle(i,20+i,5,0,3,4.5,1.8) for i in range(3,11))
                return frame
        records=[]
        for weight in (0.,.5):
            with self.env(session=Many,reward=dict(risk_cost_weight=weight)) as env:
                env.reset();obs,reward,terminal,truncated,info=env.step([1.])
                self.assertEqual(info['trajectory_risk']['npc_count'],9)
                self.assertEqual(info['trajectory_risk']['source_frame'],10)
                records.append((obs,reward,terminal,truncated,info))
        for key in ('state','route'):np.testing.assert_array_equal(records[0][0][key],records[1][0][key])
        self.assertEqual(records[0][1:4],records[1][1:4])
        self.assertEqual(records[0][4]['applied_control'],records[1][4]['applied_control'])
        self.assertEqual(records[0][4]['reward_components'],records[1][4]['reward_components'])
        self.assertEqual(records[0][4]['cost'],0.)
        self.assertGreater(records[1][4]['cost'],0.)

    def test_ttc_is_diagnostic_only_and_prediction_does_not_enter_reward(self):
        config=load_config({});before=dict(station=0)
        after=dict(station=.4,lateral=0,lane_width=4,remaining=20,curvature=0,min_ttc_s=0.)
        args=(config,before,after,EgoState(0,0,0,4),0.,0.,'running',.1)
        reward0,cost0,parts0=reward_and_cost(*args,predicted_risk=0.)
        reward1,cost1,parts1=reward_and_cost(*args,predicted_risk=.3)
        self.assertEqual((reward0,parts0),(reward1,parts1))
        self.assertEqual(cost0,0.);self.assertEqual(cost1,.3)

    def test_reset_diagnostics_do_not_retain_previous_source_frame(self):
        with self.env() as env:
            env.reset();env.step([1.]);_,info=env.reset()
            self.assertEqual(info['cost'],0.)
            self.assertIsNone(info['trajectory_risk']['source_frame'])
            self.assertEqual(info['trajectory_risk']['weighted_risk_sum'],0.)


if __name__=='__main__':unittest.main()

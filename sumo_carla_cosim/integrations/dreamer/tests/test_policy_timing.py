from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


class Clock:
    value=0.
    def __call__(self):return self.value


class Destination:
    def __init__(self,clock):self.clock=clock;self.packets=[]
    def call(self,name,packet):
        self.packets.append((name,packet))
        self.clock.value+=100  # Publishing is not part of policy inference.


class PolicyTimingTests(unittest.TestCase):
    def test_elapsed_time_excludes_publishing_and_preserves_actions_and_state(self):
        from embodied.run.policy_timing import measure_policy
        clock=Clock();env=Destination(clock)
        actions=dict(action=np.array([[.2],[.4]],np.float32));carry={'state':1}
        def policy(obs,state,**kwargs):
            self.assertEqual(kwargs,dict(mode='train'))
            clock.value+=.012
            return actions,carry
        measured=measure_policy(policy,env,'train',clock=clock)
        out,state=measured(dict(is_first=np.zeros(2,bool)),None,mode='train')
        self.assertIs(out,actions);self.assertIs(state,carry)
        name,packet=env.packets[0]
        self.assertEqual(name,'record_policy_timing')
        self.assertAlmostEqual(packet['duration_ms'],12.)
        self.assertEqual(packet['batch_size'],2)
        self.assertEqual(packet['phase'],'train')

    def test_waits_for_asynchronous_outputs_and_state_before_stopping_clock(self):
        from embodied.run.policy_timing import measure_policy
        clock=Clock();env=Destination(clock);waited=[]
        class Pending:
            def block_until_ready(self):
                waited.append(True);clock.value+=.020
        pending=Pending()
        def policy(obs,state):
            clock.value+=.003
            return dict(action=np.zeros((1,1),np.float32)),{'latent':(pending,)}
        _,state=measure_policy(policy,env,'eval',clock=clock)(dict(is_first=np.zeros(1,bool)),None)
        self.assertEqual(waited,[True]);self.assertIs(state['latent'][0],pending)
        self.assertAlmostEqual(env.packets[0][1]['duration_ms'],23)

    def test_disabled_and_failed_calls_do_not_publish_fake_measurements(self):
        from embodied.run.policy_timing import measure_policy
        clock=Clock();env=Destination(clock)
        def fail(obs,state):raise RuntimeError('policy failed')
        self.assertIs(measure_policy(fail,env,'train',enabled=False),fail)
        with self.assertRaisesRegex(RuntimeError,'policy failed'):
            measure_policy(fail,env,'train')(dict(is_first=np.zeros(2,bool)),None)
        self.assertEqual(env.packets,[])

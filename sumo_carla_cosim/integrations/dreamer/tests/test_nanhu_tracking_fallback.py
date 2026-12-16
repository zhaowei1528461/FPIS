"""Exercise the real remote worker protocol with lateral fallback exhaustion."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


class TrackingProcessTests(unittest.TestCase):
    def test_process_returns_is_last_then_resets_without_worker_error(self):
        from embodied.core.parallel import Parallel
        project=str(ROOT.parent/'sumo_carla_cosim')
        def ctor():
            from embodied.envs.nanhu_cosim import NanhuCosim
            env=NanhuCosim(project_dir=project,config=dict(
                backend='bicycle',dashboard=False,log_dir=None))
            from python_onsite.rl_env import NanhuCosimEnv
            from python_onsite.models import EgoState
            from python_onsite.simulation_session import SimulationFrame
            from python_onsite.trajectory import quintic
            class Session:
                max_steer=40
                def __init__(self,*args):self.frame=0
                def reset(self,*args):
                    return SimulationFrame(EgoState(0,.1,0,5),[],0,0.)
                def advance(self,decision):
                    self.frame+=1
                    return SimulationFrame(EgoState(0,.1,0,5),[],self.frame,self.frame*.1)
                def close(self):pass
            inner=NanhuCosimEnv(env._env.config,session_factory=Session)
            inner._plan=lambda request:dict(coordinate_frame=dict(name='map'),points=[dict(
                x=i*.5,y=0,z=0,yaw=0,kappa=0,s=i*.5,lane_width=3.5) for i in range(201)])
            original_reset=inner.reset
            def reset(*args,**kwargs):
                result=original_reset(*args,**kwargs)
                inner.controller.spatial_profile=(0.,quintic(.1,.2,0.,0.,0.,0.,10.))
                inner.controller.spatial_profile_length=10.
                return result
            inner.reset=reset
            env._env.close();env._env=inner
            return env
        env=Parallel(ctor,'process')
        action=dict(action=np.array([.5],np.float32),reset=False)
        try:
            self.assertTrue(env.step(dict(action,reset=True))()['is_first'])
            for _ in range(3):self.assertFalse(env.step(action)()['is_last'])
            obs=env.step(action)()
            self.assertTrue(obs['is_last']);self.assertFalse(obs['is_terminal'])
            self.assertEqual(env.info['reason'],'tracking_failure')
            self.assertEqual(env.info['frame'],4)
            self.assertTrue(env.step(action)()['is_first'])
            self.assertFalse(env.step(action)()['is_last'])
        finally:env.close()


if __name__=='__main__':unittest.main()

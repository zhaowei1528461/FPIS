"""Uses the repository's real Embodied spaces, wrappers, BatchEnv and Driver."""
from pathlib import Path
import sys
import unittest
import json
import os
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


class NanhuAdapterTests(unittest.TestCase):
    def make(self,steps=2):
        from embodied.envs.nanhu_cosim import NanhuCosim
        return NanhuCosim(config=dict(backend='bicycle',dashboard=False,log_dir=None,max_steps=steps))

    def test_real_spaces_first_only_on_reset_and_time_limit_bootstraps(self):
        with self.make() as env:
            obs=env.step(dict(action=np.zeros(1,np.float32),reset=True))
            self.assertTrue(obs['is_first']);self.assertEqual(obs['reward'],0)
            for key,value in obs.items():self.assertIn(value,env.obs_space[key],key)
            self.assertEqual(obs['state'].dtype,np.float32)
            self.assertEqual(obs['route'].shape,(32,))
            obs=env.step(dict(action=np.ones(1,np.float32),reset=False))
            self.assertFalse(obs['is_first']);self.assertGreater(obs['state'][0],0)
            obs=env.step(dict(action=np.ones(1,np.float32),reset=False))
            self.assertTrue(obs['is_last']);self.assertFalse(obs['is_terminal'])
            reset=env.step(dict(action=np.ones(1,np.float32),reset=False))
            self.assertTrue(reset['is_first']);self.assertEqual(reset['log_step'],0)

    def test_actual_batch_driver_records_complete_episodes(self):
        import embodied
        env=embodied.BatchEnv([self.make()],parallel=False)
        driver=embodied.Driver(env);episodes=[]
        driver.on_episode(lambda ep,worker:episodes.append(ep))
        def policy(obs,state=None,**kwargs):
            return dict(action=np.ones((1,1),np.float32)),state
        try:driver(policy,episodes=2)
        finally:env.close()
        self.assertEqual(len(episodes),2)
        for episode in episodes:
            self.assertEqual(episode['state'].shape,(3,31))
            self.assertEqual(episode['route'].shape,(3,32))
            self.assertEqual(episode['is_first'].tolist(),[True,False,False])
            self.assertTrue(episode['is_last'][-1]);self.assertFalse(episode['is_terminal'][-1])

    def test_registry_and_yaml_preset_construct_the_real_wrapped_env(self):
        import yaml
        import embodied
        import train
        presets=yaml.safe_load((ROOT/'configs.yaml').read_text(encoding='utf-8'))
        config=embodied.Config(presets['defaults']).update(presets['osrp_sumo_lag_vector']).update(presets['nanhu_cosim'])
        config=config.update({'env.cosim.backend':'bicycle','env.cosim.dashboard':False,
                              'envs.parallel':'none','wrapper.checks':True})
        env=train.make_env(config)
        try:
            action={key:space.sample() for key,space in env.act_space.items()};action['reset']=True
            obs=env.step(action)
            self.assertTrue(obs['is_first'])
            self.assertEqual(obs['state'].shape,(31,));self.assertEqual(obs['route'].shape,(32,))
        finally:env.close()

    def test_process_backed_batch_environment_uses_the_registered_adapter(self):
        import yaml
        import embodied
        import train
        presets=yaml.safe_load((ROOT/'configs.yaml').read_text(encoding='utf-8'))
        config=embodied.Config(presets['defaults']).update(presets['osrp_sumo_lag_vector']).update(presets['nanhu_cosim'])
        config=config.update({'env.cosim.backend':'bicycle','env.cosim.dashboard':False})
        env=train.make_envs(config)
        try:
            obs=env.step(dict(action=np.zeros((2,1),np.float32),reset=np.ones(2,bool)))
            self.assertEqual(obs['state'].shape,(2,31));self.assertTrue(obs['is_first'].all())
            obs=env.step(dict(action=np.ones((2,1),np.float32),reset=np.zeros(2,bool)))
            self.assertFalse(obs['is_first'][0]);self.assertGreater(obs['state'][0,0],0)
        finally:env.close()

    def test_two_process_workers_reused_for_eval_without_advancing_training_curriculum(self):
        import yaml
        import embodied
        import train
        from embodied.run.shared_eval import make_eval_env,make_drivers
        presets=yaml.safe_load((ROOT/'configs.yaml').read_text(encoding='utf-8'))
        config=embodied.Config(presets['defaults']).update(presets['osrp_sumo_lag_vector']).update(presets['nanhu_cosim'])
        project=Path(os.environ.get('NANHU_COSIM_ROOT',ROOT.parent/'sumo_carla_cosim'))
        course=project/'examples/nanhu_rl_env.json'
        with tempfile.TemporaryDirectory() as directory:
            settings=json.loads(course.read_text(encoding='utf-8'))
            settings.update(backend='bicycle',dashboard=False,log_dir=None,max_steps=2)
            path=Path(directory)/'env.json';path.write_text(json.dumps(settings),encoding='utf-8')
            config=config.update({'env.cosim.config_file':str(path),'env.cosim.backend':'bicycle',
                                  'env.cosim.dashboard':False})
            env=train.make_envs(config)
            evaluation=make_eval_env(config,env,lambda *a,**kw:self.fail('Created extra eval workers'))
            driver,evaluate=make_drivers(env,evaluation)
            starts={0:[],1:[]};eval_starts=[];eval_episodes=[]
            driver.on_step(lambda tr,w:starts[w].append(int(np.asarray(tr['log_scene_id']).item())) if tr['is_first'] else None)
            evaluate.on_step(lambda tr,w:eval_starts.append(int(np.asarray(tr['log_scene_id']).item())) if tr['is_first'] else None)
            evaluate.on_episode(lambda ep,w:eval_episodes.append(ep))
            def policy(obs,state=None):
                mask=obs['log_policy_dual_mask']*obs['log_policy_dual_enabled']
                return dict(action=np.full((len(mask),1),.5,np.float32),log_use_dual=mask),state
            try:
                self.assertIs(evaluation._envs[0],env._envs[0])
                driver(policy,steps=4,dual_enabled=True,dual_ratio=.5)
                evaluate(policy,episodes=1)
                driver(policy,steps=2,dual_enabled=True,dual_ratio=.5)
                evaluate(policy,episodes=1)
                driver(policy,steps=2,dual_enabled=True,dual_ratio=.5)
                self.assertEqual(starts,{0:[1,3,5],1:[2,4,6]})
                self.assertEqual(eval_starts,[1,3])
                self.assertTrue(all((ep['log_use_dual']==0).all() for ep in eval_episodes))
                evaluation.close()
                obs=env.step(dict(action=np.zeros((2,1),np.float32),reset=np.zeros(2,bool)))
                self.assertEqual(obs['state'].shape,(2,31))
            finally:env.close()

    def test_adapter_eval_failure_restores_random_schedule_and_log_directory(self):
        from embodied.envs.nanhu_cosim import NanhuCosim
        with tempfile.TemporaryDirectory() as directory:
            env=NanhuCosim(config=dict(backend='bicycle',dashboard=False,log_dir=directory,
                                      max_steps=1,scene_mode='random',stop_scene=10))
            try:
                env.step(dict(action=np.zeros(1,np.float32),reset=True))
                with self.assertRaisesRegex(RuntimeError,'Finish the training episode'):
                    env.begin_evaluation()
                env.step(dict(action=np.zeros(1,np.float32),reset=False))
                selection=env._env._selection_index;rng=env._env._rng.getstate();folder=env._env.config.log_dir
                env.begin_evaluation()
                env.step(dict(action=np.zeros(1,np.float32),reset=True))
                env.end_evaluation()
                self.assertEqual(env._env._selection_index,selection)
                self.assertEqual(env._env._rng.getstate(),rng)
                self.assertEqual(env._env.config.log_dir,folder)
                self.assertTrue(env._done)
                summaries=[json.loads(line) for line in (Path(folder)/'evaluation/episodes.jsonl').read_text().splitlines()]
                self.assertEqual(summaries[-1]['reason'],'evaluation_interrupted')
            finally:env.close()

    def test_policy_timing_reaches_process_dashboard_and_skips_terminal_actions(self):
        import yaml
        import embodied
        import train
        from embodied.run.shared_eval import make_eval_env,make_drivers
        from embodied.run.policy_timing import measure_policy
        presets=yaml.safe_load((ROOT/'configs.yaml').read_text(encoding='utf-8'))
        config=embodied.Config(presets['defaults']).update(presets['osrp_sumo_lag_vector']).update(presets['nanhu_cosim'])
        project=Path(os.environ.get('NANHU_COSIM_ROOT',ROOT.parent/'sumo_carla_cosim'))
        with tempfile.TemporaryDirectory() as directory:
            settings=json.loads((project/'examples/nanhu_rl_env.json').read_text(encoding='utf-8'))
            settings.update(backend='bicycle',dashboard=True,dashboard_port=0,open_browser=False,log_dir=None,max_steps=2)
            path=Path(directory)/'env.json';path.write_text(json.dumps(settings),encoding='utf-8')
            config=config.update({'env.cosim.config_file':str(path),'env.cosim.backend':'bicycle',
                'env.cosim.dashboard':True,'env.cosim.dashboard_port':0,'env.cosim.open_browser':False})
            env=train.make_envs(config)
            evaluation=make_eval_env(config,env,train.make_envs)
            driver,evaluate=make_drivers(env,evaluation)
            def policy(obs,state=None):return dict(action=np.zeros((len(obs['is_first']),1),np.float32)),state
            measured=measure_policy(policy,env,'train')
            eval_info=[]
            evaluate.on_step(lambda row,w:eval_info.append(evaluation._envs[0].info) if not row['is_last'] else None)
            try:
                driver(measured,steps=2,dual_enabled=True,dual_ratio=.5)
                info=env._envs[0].info;timing=info['policy_inference']
                self.assertGreaterEqual(timing['duration_ms'],0)
                self.assertEqual(timing['batch_size'],2);self.assertEqual(timing['phase'],'train')
                self.assertEqual(timing['input_frame'],info['frame'])
                driver(measured,steps=4,dual_enabled=True,dual_ratio=.5)
                self.assertNotIn('policy_inference',env._envs[0].info)
                evaluate(measure_policy(policy,evaluation,'eval'),episodes=1)
                self.assertEqual(len(eval_info),2)
                self.assertTrue(all(i['policy_inference']['phase']=='eval' for i in eval_info))
                self.assertTrue(all(i['policy_inference']['batch_size']==1 for i in eval_info))
            finally:env.close()

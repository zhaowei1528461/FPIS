"""Tiny CPU Dreamer smoke; synthetic data, no simulator or training checkpoint."""
import importlib
from pathlib import Path
import sys
import types
import numpy as np
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
package=types.ModuleType('_numerics_smoke_package');package.__path__=[str(ROOT)]
sys.modules[package.__name__]=package


def main():
    import embodied
    import jax
    Agent=importlib.import_module(package.__name__+'.agent').Agent
    config=embodied.Config(Agent.configs['defaults']).update(Agent.configs['osrp_sumo_lag_vector']).update(Agent.configs['nanhu_cosim'])
    config=config.update({'jax.platform':'cpu','jax.precision':'float32','jax.jit':True,
        'jax.policy_devices':[0],'jax.train_devices':[0],'jax.logical_cpus':0,
        'batch_size':2,'batch_length':4,'imag_horizon':3,
        'rssm.deter':16,'rssm.units':16,'rssm.stoch':2,'rssm.classes':2,
        r'.*\.layers':1,r'.*\.units':16,r'.*\.mlp_layers':1,r'.*\.mlp_units':16})
    obs=dict(state=embodied.Space(np.float32,(31,)),route=embodied.Space(np.float32,(32,)),
        reward=embodied.Space(np.float32),cost=embodied.Space(np.float32),
        is_first=embodied.Space(bool),is_last=embodied.Space(bool),is_terminal=embodied.Space(bool))
    acts=dict(action=embodied.Space(np.float32,(1,),-1.,1.),reset=embodied.Space(bool))
    agent=Agent(obs,acts,embodied.Counter(),config)
    data={k:np.zeros((2,4)+space.shape,space.dtype) for k,space in {**obs,**acts}.items()}
    data['is_first'][:,0]=True
    state=None
    for _ in range(3):_,state,_=agent.train(data,state)
    observation={k:v[:,0] for k,v in data.items() if k in obs}
    action,carry=agent.policy(observation,mode='train')
    assert action['action'].shape==(2,1)
    assert np.isfinite(action['action']).all()
    assert '_numerics' not in action
    if '--capture-and-replay' in sys.argv:
        failure=importlib.import_module(package.__name__+'.numerical_failure')
        with tempfile.TemporaryDirectory() as folder:
            rng=agent._next_rngs(agent.train_devices)
            batch=agent._convert_inps(data,agent.train_devices)
            payload=jax.device_get(dict(variables=agent.varibs,batch=batch,carry=state,rng=rng,metrics={}))
            path=failure.save_failure(folder,payload,config=dict(config),obs_space=obs,act_space=acts,
                update=4,error='healthy replay smoke',source_root=ROOT)
            subprocess.run([sys.executable,'-X','utf8',str(ROOT/'replay_numerics_failure.py'),
                str(path),'--platform','cpu'],check=True)
            print('PASS: actual-model failure-input bundle and debug-mode replay roundtrip')
    # Exercise the actual encoder marker, not a mock flag.
    key=next(k for k in agent.varibs if '/wm/enc/' in k and k.endswith('/kernel'))
    old=np.asarray(jax.device_get(agent.varibs[key]))
    agent.varibs[key]=jax.device_put(np.full_like(old,np.nan),agent.policy_devices[0])
    try:agent.policy(observation,mode='train')
    except FloatingPointError as error:
        assert 'encoder' in str(error),str(error)
        print('EXPECTED LOCALIZED ERROR:',error)
    else:raise AssertionError('Corrupted encoder was not detected')
    print('PASS: three real tiny Dreamer train calls, finite policy action, reserved markers stripped, actual encoder NaN localized')


if __name__=='__main__':main()

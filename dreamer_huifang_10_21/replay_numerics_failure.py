"""Replay one locally recorded update under JAX numerical debugging, no CARLA."""
import argparse
from contextlib import contextmanager, nullcontext
import importlib
import gc
import inspect
import json
import math
import os
from pathlib import Path
import sys
import textwrap
import types

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))


@contextmanager
def probe_truncated_normal_endpoints():
  """Change only the derivative at ±1 in the replay's truncated sampler."""
  import jax
  import jax.numpy as jnp
  from jax._src import random

  @jax.custom_jvp
  def erf_inv(u):
    return jax.lax.erf_inv(u)

  @erf_inv.defjvp
  def erf_inv_jvp(primals, tangents):
    (u,), (du,) = primals, tangents
    y = erf_inv(u)
    endpoint = jnp.abs(u) == 1
    # With finite truncation bounds, the sampler clips these infinite draws.
    # Avoid multiplying the resulting zero cotangent by an infinite slope.
    exp_term = jnp.exp(jnp.square(jnp.where(endpoint, 0, y)))
    slope = jnp.where(endpoint, 0, exp_term)
    coefficient = jnp.asarray(math.sqrt(math.pi) / 2, dtype=u.dtype)
    return y, coefficient * (du * slope)

  original = random._truncated_normal
  source = textwrap.dedent(inspect.getsource(original))
  call = 'out = sqrt2 * lax.erf_inv(u)'
  if source.count(call) != 1:
    raise RuntimeError('The installed JAX truncated sampler has an unrecognized implementation.')
  # Reuse the installed sampler's exact shape handling, PRNG and clipping.
  namespace = dict(vars(random), _probe_erf_inv=erf_inv)
  source = source.replace(call, 'out = sqrt2 * _probe_erf_inv(u)')
  exec(compile(source, '<replay endpoint probe>', 'exec'), namespace)
  random._truncated_normal = namespace['_truncated_normal']
  try:
    yield
  finally:
    random._truncated_normal = original


def main(argv=None):
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument('bundle',type=Path)
  parser.add_argument('--platform',choices=('cpu','gpu'))
  parser.add_argument('--no-debug-nans',action='store_true',help='Check optimizer flags without primitive NaN/Inf debugging')
  parser.add_argument('--probe-erf-inv',action='store_true',
      help='Replay with a finite sampler endpoint derivative and report optimizer flags')
  parser.add_argument('--allow-version-mismatch',action='store_true')
  parser.add_argument('--allow-source-change',action='store_true')
  args=parser.parse_args(argv)
  from numerical_failure import load_failure,restore_spaces,finite_balance_stats,versions,RUNTIME_ENV
  # Restore device visibility/compiler settings before unpickling Optax state,
  # which may import JAX. Explicit platform overrides are comparison runs.
  preview=json.loads((args.bundle/'metadata.json').read_text(encoding='utf-8'))
  if args.platform is None:
    for name in RUNTIME_ENV:
      value=preview.get('runtime_env',{}).get(name)
      if value is None:os.environ.pop(name,None)
      else:os.environ[name]=value
  elif args.platform=='cpu':os.environ['JAX_PLATFORMS']='cpu'
  info,payload=load_failure(args.bundle,ROOT,args.allow_version_mismatch,args.allow_source_change)
  import embodied
  import jax
  # Agent construction traces a dummy update to initialize Ninjax state. An
  # inherited JAX_DEBUG_INFS can stop in the sampler before the saved update.
  jax.config.update('jax_debug_nans',False)
  jax.config.update('jax_debug_infs',False)
  package=types.ModuleType('_numerics_replay_agent');package.__path__=[str(ROOT)]
  sys.modules[package.__name__]=package
  utils=importlib.import_module(package.__name__+'.jaxutils')
  # These affect diagnostics only, not the training loss. Avoid intentional
  # empty-class NaNs so the debugger stops at the real forward/backward op.
  utils.balance_stats=finite_balance_stats
  Agent=importlib.import_module(package.__name__+'.agent').Agent
  config=embodied.Config(info['config'])
  platform=args.platform or config.jax.platform
  overrides={'jax.platform':platform,'jax.debug_nans':False}
  if args.platform is not None:overrides.update({'jax.policy_devices':[0],'jax.train_devices':[0]})
  config=config.update(overrides)
  print('Captured update:',info['update'],flush=True)
  print('Captured versions:',info['versions'],flush=True)
  print('Replay versions:',versions(),flush=True)
  print('Replay platform:',platform,'; use the original GPU/backend for closest reproduction',flush=True)
  agent=Agent(restore_spaces(info['obs_space']),restore_spaces(info['act_space']),embodied.Counter(),config)
  device=agent.train_devices[0]
  # Do not keep a second initialized parameter/Adam tree on the replay GPU.
  jax.tree_util.tree_map(lambda x:x.block_until_ready() if hasattr(x,'block_until_ready') else x,agent.varibs)
  agent.varibs={}
  if hasattr(agent,'policy_varibs'):agent.policy_varibs={}
  gc.collect()
  variables=jax.device_put(payload['variables'],device)
  agent.varibs=variables
  batch=jax.device_put(payload['batch'],device)
  carry=jax.device_put(payload['carry'],device)
  rng=jax.device_put(payload['rng'],device)
  debug=not (args.no_debug_nans or args.probe_erf_inv)
  jax.config.update('jax_debug_nans',debug)
  jax.config.update('jax_debug_infs',debug)
  # Use the captured key directly, not agent.train() which would draw a new key.
  print('Running captured update:',info['update'],flush=True)
  if args.probe_erf_inv:
    print('Replay mode: erf_inv endpoint derivative probe',flush=True)
  with probe_truncated_normal_endpoints() if args.probe_erf_inv else nullcontext():
    (outs,state,metrics),updated=agent._train(variables,rng,batch,carry)
  metrics=jax.device_get(metrics)
  from numerics import check_optimizer_metrics
  if not debug:
    for name in ('main_actor_actor_opt_loss_unscaled', 'main_actor_main_action_maxabs',
                 'main_actor_actor_opt_grads_finite', 'main_actor_actor_opt_grad_norm',
                 'main_actor_actor_opt_update_applied'):
      if name in metrics:
        print(f'{name} = {metrics[name]}',flush=True)
  check_optimizer_metrics(metrics,utils.Optimizer.NUMERICS,info['update'])
  print('Replay completed with finite optimizer updates; this run did not reproduce the recorded failure.',flush=True)
  print('No replayed state was applied to the original training checkpoint.',flush=True)
  return 0


if __name__=='__main__':raise SystemExit(main())

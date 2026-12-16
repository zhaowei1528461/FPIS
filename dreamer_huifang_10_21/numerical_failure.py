"""Write reproducible numerical-failure inputs only on a fatal training call."""
from datetime import datetime,timezone
from importlib import metadata
from pathlib import Path
import hashlib
import json
import os
import pickle
import uuid
import numpy as np

SOURCE_FILES=('agent.py','behaviors.py','nets.py','ninjax.py','jaxutils.py',
              'jaxagent.py','numerics.py','numerical_failure.py')
RUNTIME_ENV=('CUDA_VISIBLE_DEVICES','XLA_FLAGS','JAX_PLATFORMS','JAX_ENABLE_X64',
             'JAX_DEFAULT_MATMUL_PRECISION','NVIDIA_TF32_OVERRIDE')


def versions():
  result={}
  for name in ('jax','jaxlib','optax','tensorflow-probability','numpy'):
    try:result[name]=metadata.version(name)
    except metadata.PackageNotFoundError:result[name]=None
  return result


def fingerprints(root):
  root=Path(root)
  return {name:hashlib.sha256((root/name).read_bytes()).hexdigest()
          for name in SOURCE_FILES if (root/name).is_file()}


def space_spec(spaces):
  def bounds(value):
    if isinstance(value,list):return [bounds(x) for x in value]
    if isinstance(value,float) and not np.isfinite(value):return str(value)
    return value
  return {name:dict(dtype=space.dtype.name,shape=list(space.shape),
      low=bounds(np.asarray(space.low).tolist()),high=bounds(np.asarray(space.high).tolist()))
      for name,space in spaces.items()}


def restore_spaces(spec):
  import embodied
  return {name:embodied.Space(np.dtype(item['dtype']),tuple(item['shape']),
      np.asarray(item['low'],dtype=item['dtype']),np.asarray(item['high'],dtype=item['dtype']))
      for name,item in spec.items()}


def save_failure(directory,payload,*,config,obs_space,act_space,update,error,
                 source_root,train_devices=1):
  """Payload must already be on host; preserve dtype, PyTree and PRNG exactly."""
  now=datetime.now(timezone.utc)
  path=Path(directory).expanduser().resolve()/('update_%08d_%s_%s'%(
      update,now.strftime('%Y%m%dT%H%M%S'),uuid.uuid4().hex[:8]))
  path.mkdir(parents=True,exist_ok=False)
  temporary=path/'inputs.pkl.tmp'
  with temporary.open('wb') as stream:
    pickle.dump(payload,stream,protocol=4)
    stream.flush();os.fsync(stream.fileno())
  os.replace(str(temporary),str(path/'inputs.pkl'))
  digest=hashlib.sha256()
  with (path/'inputs.pkl').open('rb') as stream:
    for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
  info=dict(schema='dreamer-numerics-failure/1',created_utc=now.isoformat(),
      update=int(update),error=str(error),config=dict(config),versions=versions(),
      sources=fingerprints(source_root),train_devices=int(train_devices),
      runtime_env={name:os.environ.get(name) for name in RUNTIME_ENV},
      obs_space=space_spec(obs_space),act_space=space_spec(act_space),
      inputs_sha256=digest.hexdigest())
  (path/'metadata.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
  return path


def load_failure(path,source_root,allow_version_mismatch=False,allow_source_change=False):
  """Load only a failure bundle generated locally by this training package."""
  path=Path(path)
  info=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
  if info.get('schema')!='dreamer-numerics-failure/1':raise ValueError('Unknown failure bundle schema')
  if info.get('train_devices')!=1:raise ValueError('Replay currently supports a captured single-device training call only')
  actual=versions()
  mismatch={name:(expected,actual.get(name)) for name,expected in info['versions'].items()
            if expected!=actual.get(name)}
  if mismatch and not allow_version_mismatch:
    raise ValueError('Library versions differ from capture: %s; use the original environment or explicitly --allow-version-mismatch'%mismatch)
  current=fingerprints(source_root)
  changed=[name for name,digest in info['sources'].items() if current.get(name)!=digest]
  if changed and not allow_source_change:
    raise ValueError('Source files differ from capture: %s; explicitly --allow-source-change for a comparison'%changed)
  raw=(path/'inputs.pkl').read_bytes()
  if hashlib.sha256(raw).hexdigest()!=info['inputs_sha256']:raise ValueError('Failure input file hash mismatch')
  return info,pickle.loads(raw)


def finite_balance_stats(dist,target,thres):
  """Replay-only equivalent on populated classes; empty diagnostics become 0.

  This function is never substituted during normal training. It removes only
  intentional 0/0 diagnostic statistics so debug_nans can locate the real op.
  """
  import jax.numpy as jnp
  pos=(target.astype(jnp.float32)>thres).astype(jnp.float32)
  neg=1-pos
  pred=(dist.mean().astype(jnp.float32)>thres).astype(jnp.float32)
  loss=-dist.log_prob(target)
  return dict(pos_loss=(loss*pos).sum()/jnp.maximum(pos.sum(),1.),
      neg_loss=(loss*neg).sum()/jnp.maximum(neg.sum(),1.),
      pos_acc=(pred*pos).sum()/jnp.maximum(pos.sum(),1.),
      neg_acc=((1-pred)*neg).sum()/jnp.maximum(neg.sum(),1.),
      rate=pos.mean(),avg=target.astype(jnp.float32).mean(),
      pred=dist.mean().astype(jnp.float32).mean())

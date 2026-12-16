"""Transactional JAX updates and field-specific host numerical diagnostics."""
import numpy as np


def assert_finite(tree,stage,path=''):
  if isinstance(tree,dict):
    for key,value in tree.items():
      assert_finite(value,stage,path+'/'+str(key))
  elif isinstance(tree,(tuple,list)):
    for index,value in enumerate(tree):
      assert_finite(value,stage,path+'/'+str(index))
  elif tree is not None:
    value=np.asarray(tree)
    if value.dtype.kind in 'fc' and not np.isfinite(value).all():
      bad=np.argwhere(~np.isfinite(value))
      raise FloatingPointError(
          '%s: nonfinite field %s, shape=%s dtype=%s first_bad_index=%s; '
          'no replacement action/state was emitted' % (
              stage,path or '/',value.shape,value.dtype,bad[0].tolist()))


def tree_all_finite(tree):
  import jax
  import jax.numpy as jnp
  leaves=jax.tree_util.tree_leaves(tree)
  return (jnp.stack([jnp.isfinite(x).all() for x in leaves]).all()
          if leaves else jnp.asarray(True))


def guarded_update(opt,params,grads,state,loss,allow_grad_overflow=False):
  """Return an all-finite candidate or preserve both old params and Optax state.

  No additional optimizer state is introduced. The FP16 caller alone decides
  whether a gradient overflow can be retried by lowering its existing scale.
  """
  import jax
  import jax.numpy as jnp
  import optax
  tree_map=jax.tree_util.tree_map
  norm=optax.global_norm(tree_map(lambda x:x.astype(jnp.float32),grads))
  loss_ok=jnp.isfinite(loss).all()
  grad_ok=tree_all_finite(grads)
  param_ok=tree_all_finite(params)
  state_ok=tree_all_finite(state)
  norm_ok=jnp.isfinite(norm)
  ready=loss_ok & grad_ok & param_ok & state_ok & norm_ok

  def candidate(_):
    updates,new_state=opt.update(grads,state,params)
    new_params=optax.apply_updates(params,updates)
    flags=jnp.stack([tree_all_finite(updates),tree_all_finite(new_state),tree_all_finite(new_params)])
    update_norm=optax.global_norm(tree_map(lambda x:x.astype(jnp.float32),updates))
    flags=flags.at[0].set(flags[0] & jnp.isfinite(update_norm))
    accepted=flags.all()
    pp,ss=jax.lax.cond(accepted,lambda _:(new_params,new_state),lambda _:(params,state),None)
    return pp,ss,accepted,flags,jnp.where(accepted,update_norm,0.)

  def reject(_):
    return params,state,jnp.asarray(False),jnp.ones(3,dtype=bool),jnp.asarray(0.,jnp.float32)

  new_params,new_state,applied,flags,update_norm=jax.lax.cond(ready,candidate,reject,None)
  # Lowering AMP scale can repair elementwise overflow, but cannot repair a
  # genuinely overflowing unscaled norm made from otherwise finite gradients.
  retry=(jnp.asarray(allow_grad_overflow) & loss_ok & param_ok & state_ok & (~grad_ok))
  fatal=(~applied) & (~retry)

  def bad_index(tree):
    leaves=jax.tree_util.tree_leaves(tree)
    if not leaves:return jnp.asarray(-1,jnp.int32)
    bad=jnp.stack([~jnp.isfinite(x).all() for x in leaves])
    return jnp.where(bad.any(),jnp.argmax(bad),-1).astype(jnp.int32)

  leaves=jax.tree_util.tree_leaves(grads)
  count=sum(x.size for x in leaves)
  zero_count=sum(jnp.sum(x==0) for x in leaves)
  metrics=dict(numerics_error=fatal.astype(jnp.float32),
      update_applied=applied.astype(jnp.float32),
      update_rejected=(~applied).astype(jnp.float32),
      loss_finite=loss_ok.astype(jnp.float32),grads_finite=grad_ok.astype(jnp.float32),
      params_finite=param_ok.astype(jnp.float32),optstate_finite=state_ok.astype(jnp.float32),
      grad_norm_finite=norm_ok.astype(jnp.float32),updates_finite=flags[0].astype(jnp.float32),
      candidate_state_finite=flags[1].astype(jnp.float32),
      candidate_params_finite=flags[2].astype(jnp.float32),
      bad_grad_index=bad_index(grads),bad_param_index=bad_index(params),
      grad_norm=norm,update_norm=update_norm,
      grad_zero_fraction=jnp.asarray(zero_count,jnp.float32)/max(1,count))
  return new_params,new_state,metrics


def check_optimizer_metrics(metrics,registry,update):
  """Only explicit optimizer health flags are fatal; class-statistic NaNs are not."""
  failures=[]
  for key,value in metrics.items():
    if not key.endswith('_numerics_error') or not np.any(np.asarray(value)>0):continue
    prefix=key[:-len('numerics_error')]
    ident=int(np.asarray(metrics.get(prefix+'numerics_id',-1)).reshape(-1)[0])
    entry=registry.get(ident,{})
    stages=[name for name in ('loss_finite','grads_finite','params_finite','optstate_finite',
        'grad_norm_finite','updates_finite','candidate_state_finite','candidate_params_finite')
        if prefix+name in metrics and np.any(np.asarray(metrics[prefix+name])<1)]
    paths=[]
    for kind in ('grad','param'):
      values=np.asarray(metrics.get(prefix+'bad_'+kind+'_index',-1)).reshape(-1)
      for index in values:
        index=int(index)
        if index>=0:
          names=entry.get('params',())
          paths.append('%s=%s'%(kind,names[index] if index<len(names) else 'leaf[%s]'%index))
    detail=(', '.join(paths) if paths else 'gradient norm overflow' if 'grad_norm_finite' in stages
            else 'inspect optimizer state/candidate update')
    failures.append('optimizer %s (%s); %s' % (
        entry.get('path',prefix.rstrip('_')),','.join(stages) or 'health flag',detail))
  if failures:
    # Pytree dict keys may be sorted by JAX, so dictionary order is not the
    # optimizer execution order. Include every failure without claiming an order.
    raise FloatingPointError(
        'Training update %s rejected nonfinite updates:\n - %s\n'
        'Rejected optimizers retained their parameters and optimizer state. '
        'No NaN action was substituted.' % (update,'\n - '.join(failures)))

"""Measure completed policy calls; publish display metadata outside the timer."""
import functools
import time


def _wait_until_ready(value):
    if isinstance(value,dict):
        for item in value.values():_wait_until_ready(item)
    elif isinstance(value,(tuple,list)):
        for item in value:_wait_until_ready(item)
    else:
        wait=getattr(value,'block_until_ready',None)
        if callable(wait):wait()


def measure_policy(policy,env,phase,enabled=True,clock=None):
    if not enabled:return policy
    if phase not in ('train','eval'):raise ValueError('Unsupported policy timing phase')
    clock=clock or time.perf_counter
    sequence=0

    @functools.wraps(policy)
    def measured(obs,state=None,**kwargs):
        nonlocal sequence
        started=clock()
        actions,carry=policy(obs,state,**kwargs)
        # JAXAgent already device_gets its outputs. Waiting explicitly also
        # supports another policy that returns asynchronous array leaves.
        _wait_until_ready((actions,carry))
        elapsed=(clock()-started)*1000.
        sequence+=1
        env.call('record_policy_timing',dict(duration_ms=elapsed,
            batch_size=len(obs['is_first']),phase=phase,sequence=sequence))
        return actions,carry

    return measured

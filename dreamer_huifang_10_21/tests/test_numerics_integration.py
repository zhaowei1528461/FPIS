"""Real Ninjax/JIT optimizer integration and host-boundary regression tests."""
import importlib
import sys
import types
from pathlib import Path
import unittest
from unittest.mock import Mock
from unittest.mock import patch
import tempfile
import pickle
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
try:
    import jax
    import jax.numpy as jnp
except ImportError:
    jax=jnp=None


def load(name):
    package='_numerics_test_package'
    if package not in sys.modules:
        module=types.ModuleType(package);module.__path__=[str(ROOT)]
        sys.modules[package]=module
    return importlib.import_module(package+'.'+name)


@unittest.skipIf(jax is None, 'JAX/Optax/TFP test dependencies required')
class TruncatedActorSampling(unittest.TestCase):
    def test_clipped_action_endpoint_has_finite_actor_gradients(self):
        from jax._src import random as jax_random_impl

        nj, nets = load('ninjax'), load('nets')
        key = jax.random.PRNGKey(0)
        features = jnp.zeros((1, 2), jnp.float32)

        def actor_action():
            dist = nets.Dist((1,), 'trunc_normal', outscale=0., minstd=.1,
                            maxstd=.1, name='actor')(features)
            return dist.sample(seed=key).sum()

        sample = nj.pure(actor_action)
        _, variables = sample({}, key)
        for endpoint in (-1., 1.):
            def draw_endpoint(key, shape, dtype, minval, maxval):
                bound = minval if endpoint < 0 else maxval
                return jnp.broadcast_to(jnp.asarray(bound, dtype), shape)

            with self.subTest(endpoint=endpoint), \
                    patch.object(jax_random_impl, 'uniform', draw_endpoint), \
                    patch.object(jax.random, 'uniform', draw_endpoint):
                # Force a fresh sampler trace with the endpoint draw in place.
                jax.clear_caches()
                run = jax.jit(jax.value_and_grad(lambda state: sample(state, key)[0]))
                value, grads = run(variables)
                np.testing.assert_allclose(value, endpoint, atol=2e-6, rtol=0)
                self.assertTrue(all(np.isfinite(x).all()
                                    for x in jax.tree_util.tree_leaves(grads)))
        jax.clear_caches()


@unittest.skipIf(jax is None,'JAX/Optax/TFP test dependencies required')
class OptimizerIntegration(unittest.TestCase):
    def test_real_fp16_finite_grad_norm_overflow_is_fatal(self):
        utils=load('jaxutils');nj=load('ninjax')
        @jax.custom_vjp
        def huge(x):return x.sum()
        huge.defvjp(lambda x:(x.sum(),x),lambda x,g:(jnp.full_like(x,1e20)*g,))
        class Weights(nj.Module):
            def __call__(self):return self.get('kernel',jnp.full,(2,),.5,jnp.float32)
        previous=utils.COMPUTE_DTYPE
        try:
            utils.COMPUTE_DTYPE=jnp.float16
            w=Weights(name='norm_weights');opt=utils.Optimizer(lr=3e-5,name='norm_opt')
            run=nj.jit(nj.pure(lambda:opt(w,lambda:huge(w()))))
            metrics,state=run({},jax.random.PRNGKey(0))
            self.assertEqual(float(metrics['norm_opt_grads_finite']),1.)
            self.assertEqual(float(metrics['norm_opt_grad_norm_finite']),0.)
            self.assertEqual(float(metrics['norm_opt_numerics_error']),1.)
        finally:utils.COMPUTE_DTYPE=previous

    def test_real_optimizer_never_commits_bad_backward_in_fp32_or_fp16(self):
        utils=load('jaxutils');nj=load('ninjax')
        @jax.custom_vjp
        def broken(x):return x.sum()
        def fwd(x):return x.sum(),x
        def bwd(x,g):return (jnp.full_like(x,jnp.nan),)
        broken.defvjp(fwd,bwd)
        class Weights(nj.Module):
            def __call__(self):return self.get('kernel',jnp.full,(2,),.5,jnp.float32)
        previous=utils.COMPUTE_DTYPE
        try:
            for dtype in (jnp.float32,jnp.float16):
                utils.COMPUTE_DTYPE=dtype
                w=Weights(name='weights');opt=utils.Optimizer(lr=3e-5,name='opt')
                def run(bad):
                    def loss(bad):
                        x=w()
                        return jax.lax.cond(bad,broken,lambda v:((v-1)**2).sum(),x)
                    return opt(w,loss,bad)
                run=nj.jit(nj.pure(run))
                metrics,state=run({},jax.random.PRNGKey(0),jnp.asarray(False))
                bad_metrics,bad_state=run(state,jax.random.PRNGKey(1),jnp.asarray(True))
                np.testing.assert_array_equal(bad_state['weights/kernel'],state['weights/kernel'])
                old=jax.tree_util.tree_leaves(state['opt/state'])
                new=jax.tree_util.tree_leaves(bad_state['opt/state'])
                for a,b in zip(old,new):np.testing.assert_array_equal(a,b)
                self.assertEqual(float(bad_metrics['opt_update_applied']),0.)
                self.assertEqual(float(bad_metrics['opt_numerics_error']),float(dtype==jnp.float32))
                self.assertIn('opt_loss_unscaled',metrics)
        finally:utils.COMPUTE_DTYPE=previous


@unittest.skipIf(jax is None,'JAX/Optax/TFP test dependencies required')
class AgentBoundaryIntegration(unittest.TestCase):
    def test_q_loss_metric_does_not_select_loss_health_flag(self):
        q=object.__new__(load('agent').QFunction);q._path='q';q._submodules={}
        class Opt:
            name='q_opt'
            def __call__(self,*args,**kwargs):
                return {'q_opt_loss_finite':jnp.array(1.),'q_opt_loss':jnp.array(2.5)},{}
        q.opt=Opt();q.net=None;q.updater=lambda:None
        metrics=q.train({},jnp.array(0.))
        self.assertEqual(float(metrics['critic_opt_loss']),2.5)

    def agent(self):
        wrapper=load('jaxagent').JAXAgent
        import embodied
        agent=object.__new__(wrapper)
        agent.config=types.SimpleNamespace(precision='float32')
        agent.policy_devices=agent.train_devices=[0]
        agent.single_device=True;agent.varibs={};agent._once=False
        agent._next_rngs=lambda devices:None
        agent._convert_inps=lambda x,devices:x
        agent._convert_outs=lambda x,devices:x
        agent._convert_mets=lambda x,devices:x
        agent._updates=embodied.Counter();agent._should_metrics=lambda updates:False
        return agent

    def test_invalid_input_is_detected_before_policy_execution(self):
        agent=self.agent();agent._policy=Mock(side_effect=AssertionError('executed'))
        with self.assertRaisesRegex(FloatingPointError,'route'):
            agent.policy({'route':np.array([[np.nan]])},state={})
        agent._policy.assert_not_called()

    def test_invalid_output_carry_and_latent_markers_are_detected(self):
        for outs,state,expected in [
                ({'action':np.array([[np.nan]])},{},'action'),
                ({'action':np.array([[0.]])},{'latent':np.array([np.inf])},'latent'),
                ({'action':np.array([[0.]]),'_numerics':{'encoder':np.array(False)}},{},'encoder')]:
            agent=self.agent();agent._policy=lambda *a,**kw:((outs,state),{})
            with self.assertRaisesRegex(FloatingPointError,expected):agent.policy({},state={})

    def test_markers_are_removed_and_finite_output_preserved(self):
        agent=self.agent();a=np.array([[.4]],np.float32)
        agent._policy=lambda *args,**kw:(({'action':a,'_numerics':{'latent':True}},{}),{})
        outs,state=agent.policy({},state={})
        self.assertNotIn('_numerics',outs);np.testing.assert_array_equal(outs['action'],a)

    def test_every_training_call_checks_health_even_when_metrics_are_not_logged(self):
        agent=self.agent()
        health={'actor_opt_numerics_error':jnp.array(1.),'actor_opt_grads_finite':jnp.array(0.)}
        agent._train=lambda params,rng,data,state:(({},state,health),params)
        with self.assertRaisesRegex(FloatingPointError,'actor_opt'):
            agent.train({},state={})

    def failure_agent(self,folder):
        agent=self.agent()
        agent._numerics_failure_dir=Path(folder)
        agent._failure_config={'jax':{'precision':'float32'}}
        agent._failure_obs_space={};agent._failure_act_space={}
        agent._source_root=ROOT
        return agent

    def test_failure_records_before_variables_batch_carry_rng_and_restores_host(self):
        with tempfile.TemporaryDirectory() as folder:
            agent=self.failure_agent(folder);before={'w':jnp.array([.25])};agent.varibs=before
            agent._next_rngs=lambda devices:jnp.array([1,2],jnp.uint32)
            agent._train=lambda params,rng,data,state:(({},state,{'actor_opt_numerics_error':jnp.array(1.)}),{'w':jnp.array([9.])})
            with self.assertRaisesRegex(FloatingPointError,'Saved failure inputs'):
                agent.train({'state':jnp.array([3.])},state={'carry':jnp.array([4.])})
            self.assertIs(agent.varibs,before)
            path=next(Path(folder).glob('*/inputs.pkl'))
            with path.open('rb') as stream:payload=pickle.load(stream)
            np.testing.assert_array_equal(payload['variables']['w'],[.25])
            np.testing.assert_array_equal(payload['batch']['state'],[3.])
            np.testing.assert_array_equal(payload['carry']['carry'],[4.])
            np.testing.assert_array_equal(payload['rng'],[1,2])

    def test_capture_io_failure_keeps_original_numerical_error(self):
        with tempfile.TemporaryDirectory() as folder:
            agent=self.failure_agent(folder)
            agent._train=lambda params,rng,data,state:(({},state,{'actor_opt_numerics_error':jnp.array(1.)}),params)
            with patch.object(load('jaxagent'),'save_failure',side_effect=OSError('disk full')):
                with self.assertRaisesRegex(FloatingPointError,'actor_opt[\\s\\S]*disk full'):
                    agent.train({},state={})

    def test_healthy_training_never_writes_failure_files(self):
        with tempfile.TemporaryDirectory() as folder:
            agent=self.failure_agent(folder)
            agent._train=lambda params,rng,data,state:(({},state,{'actor_opt_numerics_error':jnp.array(0.)}),params)
            with patch.object(load('jaxagent'),'save_failure',side_effect=AssertionError('unexpected write')):
                agent.train({},state={})
            self.assertEqual(list(Path(folder).iterdir()),[])


if __name__=='__main__':unittest.main()

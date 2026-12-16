"""Fault injection for transactional optimizer updates and host diagnostics."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
try:
    import jax
    import jax.numpy as jnp
    import optax
except ImportError:
    jax=jnp=optax=None


def module():
    spec=importlib.util.spec_from_file_location('guard_under_test',ROOT/'numerics.py')
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


class HostChecks(unittest.TestCase):
    def test_reports_nested_observation_state_and_action_paths(self):
        check=module().assert_finite
        for stage,tree,path in [
                ('policy input',{'route':np.array([[0,np.nan]],np.float32)},'route'),
                ('policy carry',({'latent':np.array([np.inf])},{}),'latent'),
                ('policy output',{'action':np.array([[np.nan]],np.float32)},'action')]:
            with self.assertRaisesRegex(FloatingPointError,path):check(tree,stage)

    def test_finite_tree_does_not_modify_values(self):
        x={'state':np.array([0.,1.]),'flags':np.array([True]),'empty':({},None)}
        module().assert_finite(x,'input')
        np.testing.assert_array_equal(x['state'],[0.,1.])

    def test_optimizer_failure_names_module_stage_and_parameter(self):
        mets={'main_actor_actor_opt_numerics_error':1.,
              'main_actor_actor_opt_numerics_id':7.,
              'main_actor_actor_opt_grads_finite':0.,
              'main_actor_actor_opt_bad_grad_index':1.}
        registry={7:dict(path='agent/main/actor_opt',params=('actor/a/kernel','actor/out/kernel'))}
        with self.assertRaisesRegex(FloatingPointError,'actor/out/kernel'):
            module().check_optimizer_metrics(mets,registry,42)

    def test_intentionally_empty_class_metrics_do_not_trip_optimizer_guard(self):
        module().check_optimizer_metrics({'train/cost_pos_acc':np.nan,
            'actor_opt_numerics_error':0.}, {},42)

    def test_reports_all_failed_optimizers_instead_of_first_alphabetic_key(self):
        mets={'dual_actor_opt_numerics_error':1.,'model_opt_numerics_error':1.}
        try:module().check_optimizer_metrics(mets,{},42)
        except FloatingPointError as error:
            self.assertIn('dual_actor_opt',str(error))
            self.assertIn('model_opt',str(error))
        else:self.fail('Failed optimizers were not reported')


@unittest.skipIf(jax is None,'JAX/Optax CPU test dependencies required')
class UpdateGuardTests(unittest.TestCase):
    def assert_tree_equal(self,a,b):
        aa,ta=jax.tree_util.tree_flatten(a);bb,tb=jax.tree_util.tree_flatten(b)
        self.assertEqual(ta,tb)
        for x,y in zip(aa,bb):np.testing.assert_array_equal(x,y)

    def test_normal_adam_update_is_identical_in_eager_and_jit(self):
        opt=optax.adam(3e-5,eps=1e-5)
        p={'w':jnp.array([.5,-.2])};g={'w':jnp.array([.2,-.3])};s=opt.init(p)
        expected_u,expected_s=opt.update(g,s,p);expected_p=optax.apply_updates(p,expected_u)
        def call(p,g,s):return module().guarded_update(opt,p,g,s,jnp.array(1.))
        for fn in (call,jax.jit(call)):
            actual_p,actual_s,metrics=fn(p,g,s)
            self.assert_tree_equal(actual_p,expected_p);self.assert_tree_equal(actual_s,expected_s)
            self.assertEqual(float(metrics['update_applied']),1.)
            self.assertGreater(float(metrics['update_norm']),0.)

    def test_invalid_gradients_loss_or_norm_retain_parameters_and_adam_state(self):
        opt=optax.adam(.01);p={'a':jnp.array([1.]),'b':jnp.array([2.])};s=opt.init(p)
        def call(p,g,s,loss):return module().guarded_update(opt,p,g,s,loss)
        fn=jax.jit(call)
        for bad,loss in ((jnp.nan,1.),(jnp.inf,1.),(1.,jnp.nan),(3e38,1.)):
            g={'a':jnp.array([1.]),'b':jnp.array([bad])}
            actual_p,actual_s,m=fn(p,g,s,jnp.array(loss))
            self.assert_tree_equal(actual_p,p);self.assert_tree_equal(actual_s,s)
            self.assertEqual(float(m['numerics_error']),1.)
            self.assertEqual(float(m['update_applied']),0.)
        self.assertEqual(int(fn(p,{'a':jnp.array([0.]),'b':jnp.array([jnp.nan])},s,jnp.array(1.))[2]['bad_grad_index']),1)

    def test_candidate_parameter_and_optimizer_state_overflow_roll_back(self):
        for state_overflow in (False,True):
            def init(p):return jnp.array(3e38)
            def update(g,s,p):
                return jax.tree_util.tree_map(lambda x:jnp.full_like(x,3e38),g),s*2 if state_overflow else s
            opt=optax.GradientTransformation(init,update)
            p={'w':jnp.array([3e38])};s=opt.init(p)
            fn=jax.jit(lambda p,g,s:module().guarded_update(opt,p,g,s,jnp.array(1.)))
            actual_p,actual_s,m=fn(p,{'w':jnp.array([1.])},s)
            self.assert_tree_equal(actual_p,p);self.assert_tree_equal(actual_s,s)
            self.assertEqual(float(m['numerics_error']),1.)

    def test_fp16_recoverable_overflow_skips_but_never_applies_bad_step(self):
        # Preserve the original FP16 Optax wrapper schema; the outer guard must
        # remain safe even after the wrapper's 1000-error tolerance.
        opt=optax.apply_if_finite(optax.adam(.01),max_consecutive_errors=1000)
        p={'w':jnp.array([1.])};s=opt.init(p);g={'w':jnp.array([jnp.nan])}
        guard=module().guarded_update
        def body(i,carry):
            pp,ss,_=guard(opt,carry[0],g,carry[1],jnp.array(1.),allow_grad_overflow=True)
            return pp,ss
        pp,ss=jax.jit(lambda p,s:jax.lax.fori_loop(0,1200,body,(p,s)))(p,s)
        self.assert_tree_equal(pp,p);self.assert_tree_equal(ss,s)
        _,_,m=guard(opt,p,g,s,jnp.array(1.),allow_grad_overflow=True)
        self.assertEqual(float(m['numerics_error']),0.)
        self.assertEqual(float(m['update_applied']),0.)
        self.assertEqual(float(guard(opt,p,g,s,jnp.array(1.))[2]['numerics_error']),1.)

    def test_finite_gradients_with_overflowing_norm_are_not_fp16_retryable(self):
        opt=optax.adam(.01);p={'w':jnp.array([1.])};s=opt.init(p)
        _,_,m=module().guarded_update(opt,p,{'w':jnp.array([3e38])},s,jnp.array(1.),allow_grad_overflow=True)
        self.assertEqual(float(m['grads_finite']),1.)
        self.assertEqual(float(m['grad_norm_finite']),0.)
        self.assertEqual(float(m['numerics_error']),1.)

    def test_existing_nonfinite_checkpoint_is_reported_without_sanitizing(self):
        opt=optax.adam(.01);p={'w':jnp.array([jnp.nan])};s=opt.init(p)
        _,_,m=module().guarded_update(opt,p,{'w':jnp.array([0.])},s,jnp.array(1.))
        self.assertEqual(float(m['params_finite']),0.)
        self.assertEqual(float(m['numerics_error']),1.)


if __name__=='__main__':unittest.main()

"""Real CPU tensor tests for direct-trajectory denoising and sampling."""
import importlib
import math
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'embodied/envs'))
try:
    import torch
except ImportError:
    torch = None
try:
    subject = importlib.import_module('trajectory_diffusion')
except ImportError:
    subject = None


def normalizer_fixture():
    return {'mean': [0.]*8, 'std': [1.]*8, 'coordinate_frame': 'ego-centric',
            'normalizer_id': 'synthetic-identity', 'training_episode_ids': ['synthetic-train'], 'count': 1}


def config_fixture():
    return {'history': 3, 'future': 30, 'dt': .2, 'base_dim': 8, 'dim_mults': [1, 2],
            'condition_dim': 16, 'diffusion_steps': 8, 'beta_schedule': 'cosine'}


def condition_fixture(batch=2, history=3, neighbors=2):
    return {'ego_history': torch.randn(batch, history, 8), 'ego_mask': torch.ones(batch, history, dtype=torch.bool),
            'target_history': torch.randn(batch, history, 8), 'target_mask': torch.ones(batch, history, dtype=torch.bool),
            'neighbor_history': torch.randn(batch, history, neighbors, 8),
            'neighbor_mask': torch.ones(batch, history, neighbors, dtype=torch.bool),
            'map_segments': torch.zeros(batch, 4, 6), 'map_mask': torch.zeros(batch, 4, dtype=torch.bool),
            'scene_type': torch.zeros(batch, dtype=torch.long)}


@unittest.skipIf(torch is None, 'PyTorch runtime required; NumPy data tests remain available')
class TrajectoryDiffusionTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(subject, 'Direct trajectory diffusion module is missing')
        torch.set_num_threads(1)
        torch.manual_seed(0)

    def test_thirty_frame_forward_backward_and_real_optimizer_update(self):
        model = subject.make_model(config_fixture(), normalizer_fixture())
        condition = condition_fixture()
        future = torch.randn(2, 30, 2)
        prediction = model.denoiser(torch.randn_like(future), torch.tensor([0, 7]), condition)
        self.assertEqual(tuple(prediction.shape), (2, 30, 2))
        loss = model.training_loss(condition, future)
        self.assertTrue(torch.isfinite(loss))
        before = [p.detach().clone() for p in model.parameters()]
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        optimizer.zero_grad()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))
        optimizer.step()
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, model.parameters())))

    def test_masked_nan_neighbors_and_missing_maps_do_not_contaminate_output(self):
        model = subject.make_model(config_fixture(), normalizer_fixture())
        condition = condition_fixture()
        condition['neighbor_mask'][:] = False
        condition['neighbor_history'][:] = float('nan')
        condition['map_segments'][:] = float('nan')
        result = model.denoiser(torch.zeros(2, 30, 2), torch.zeros(2, dtype=torch.long), condition)
        self.assertTrue(torch.isfinite(result).all())
        condition['neighbor_history'] = torch.zeros(2, 3, 0, 8)
        condition['neighbor_mask'] = torch.zeros(2, 3, 0, dtype=torch.bool)
        self.assertTrue(torch.isfinite(model.training_loss(condition, torch.zeros(2, 30, 2))))

    def test_q_sample_and_posterior_use_the_same_zero_based_schedule(self):
        config = dict(config_fixture(), diffusion_steps=4, beta_schedule='linear', beta_start=.1, beta_end=.4)
        model = subject.make_model(config, normalizer_fixture())
        x = torch.ones(2, 30, 2)
        noisy = model.q_sample(x, torch.tensor([0, 3]), noise=torch.zeros_like(x))
        self.assertAlmostEqual(noisy[0, 0, 0].item(), math.sqrt(.9), places=6)
        self.assertAlmostEqual(noisy[1, 0, 0].item(), math.sqrt(.3024), places=6)
        mean, variance = model.q_posterior(x, torch.zeros_like(x), torch.tensor([0, 1]))
        self.assertAlmostEqual(mean[0, 0, 0].item(), 1., places=6)
        self.assertAlmostEqual(variance[0, 0, 0].item(), 0., places=7)
        self.assertAlmostEqual(mean[1, 0, 0].item(), .6776309271789387, places=6)
        self.assertAlmostEqual(variance[1, 0, 0].item(), .07142857142857144, places=6)

    def test_seeded_ddpm_and_actual_ddim_keep_batch_sample_and_time_axes(self):
        model = subject.make_model(config_fixture(), normalizer_fixture())
        condition = condition_fixture()
        for method, steps in (('ddpm', 8), ('ddim', 4), ('ddim', 1)):
            a = model.sample(condition, num_samples=3, method=method, steps=steps, seed=12)
            b = model.sample(condition, num_samples=3, method=method, steps=steps, seed=12)
            self.assertEqual(tuple(a.shape), (2, 3, 30, 2))
            self.assertTrue(torch.isfinite(a).all())
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertFalse(torch.equal(a[:, 0], a[:, 1]))
        self.assertTrue(model.training)

    def test_masked_future_nan_values_do_not_enter_noising_or_loss(self):
        model = subject.make_model(config_fixture(), normalizer_fixture())
        condition = condition_fixture()
        labels = torch.zeros(2, 30, 2)
        mask = torch.ones(2, 30, dtype=torch.bool)
        mask[:, -1] = False
        t, noise = torch.tensor([1, 4]), torch.zeros_like(labels)
        first = model.training_loss(condition, labels, mask, t=t, noise=noise)
        labels[:, -1] = float('nan')
        second = model.training_loss(condition, labels, mask, t=t, noise=noise)
        torch.testing.assert_close(first, second)
        mask[:] = False
        with self.assertRaisesRegex(ValueError, 'valid|mask'):
            model.training_loss(condition, labels, mask)

    def test_invalid_sampling_and_active_nonfinite_conditions_are_explicit_errors(self):
        model = subject.make_model(config_fixture(), normalizer_fixture())
        condition = condition_fixture()
        with self.assertRaises(ValueError):
            model.sample(condition, num_samples=0)
        with self.assertRaises(ValueError):
            model.sample(condition, method='ddpm', steps=4)
        condition['target_history'][0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite|Nonfinite'):
            model.training_loss(condition, torch.zeros(2, 30, 2))

    def test_model_state_round_trip_reproduces_seeded_samples(self):
        model = subject.make_model(config_fixture(), normalizer_fixture())
        clone = subject.make_model(config_fixture(), normalizer_fixture())
        clone.load_state_dict(model.state_dict(), strict=True)
        condition = condition_fixture()
        torch.testing.assert_close(model.sample(condition, seed=3, steps=4),
                                   clone.sample(condition, seed=3, steps=4), rtol=0, atol=0)

    def test_v_prediction_uses_the_exact_training_target_and_inverse_rotation(self):
        config = dict(config_fixture(), diffusion_steps=100, prediction_type='v_prediction')
        model = subject.make_model(config, normalizer_fixture())
        self.assertEqual(getattr(model, 'prediction_type', None), 'v_prediction')
        clean, noise = torch.randn(2, 30, 2), torch.randn(2, 30, 2)
        times = torch.tensor([0, 99])
        bar = model.alpha_bars[times, None, None]
        target = bar.sqrt()*noise-(1-bar).sqrt()*clean
        condition = condition_fixture()
        with mock.patch.object(model.denoiser, 'forward', return_value=target):
            self.assertEqual(float(model.training_loss(condition, clean, t=times, noise=noise)), 0.)
        with mock.patch.object(model.denoiser, 'forward', return_value=target+1):
            self.assertAlmostEqual(float(model.training_loss(condition, clean, t=times, noise=noise)), 1., places=6)
        noisy = model.q_sample(clean, times, noise)
        recovered, epsilon = model._prediction_to_start_and_noise(noisy, times, target)
        torch.testing.assert_close(recovered, clean, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(epsilon, noise, rtol=1e-6, atol=1e-6)

    def test_v_prediction_terminal_error_is_not_amplified_by_inverse_signal(self):
        config = dict(config_fixture(), diffusion_steps=100)
        epsilon = subject.make_model(config, normalizer_fixture())
        velocity = subject.make_model(dict(config, prediction_type='v_prediction'), normalizer_fixture())
        self.assertTrue(hasattr(velocity, '_prediction_to_start_and_noise'), 'Prediction conversion is missing')
        clean, noise, time = torch.zeros(2, 30, 2), torch.ones(2, 30, 2), torch.tensor([99, 99])
        noisy = epsilon.q_sample(clean, time, noise)
        bar = epsilon.alpha_bars[time, None, None]
        v = bar.sqrt()*noise-(1-bar).sqrt()*clean
        v_clean, _ = velocity._prediction_to_start_and_noise(noisy, time, v+.01)
        e_clean, _ = epsilon._prediction_to_start_and_noise(noisy, time, noise+.01)
        self.assertLess(float(v_clean.abs().max()), .011)
        self.assertGreater(float(e_clean.abs().mean()), 20.)

    def test_both_prediction_types_recover_known_trajectories_with_analytic_oracle(self):
        labels = torch.randn(2, 30, 2)
        for prediction_type in ('epsilon', 'v_prediction'):
            config = dict(config_fixture(), diffusion_steps=100, prediction_type=prediction_type)
            class Oracle(torch.nn.Module):
                def encode_condition(self, condition):
                    return torch.arange(len(labels), dtype=labels.dtype)[:, None]
                def predict_noise(self, noisy, times, context):
                    bar = self.bars[times, None, None]
                    clean = labels[context[:, 0].long()]
                    noise = (noisy-bar.sqrt()*clean)/(1-bar).sqrt()
                    return noise if prediction_type == 'epsilon' else bar.sqrt()*noise-(1-bar).sqrt()*clean
            oracle = Oracle()
            model = subject.TrajectoryDiffusion(oracle, config)
            self.assertEqual(getattr(model, 'prediction_type', None), prediction_type)
            oracle.register_buffer('bars', model.alpha_bars.clone())
            for method, steps in (('ddim', 20), ('ddim', 100), ('ddpm', 100)):
                sampled = model.sample(condition_fixture(), num_samples=3, method=method, steps=steps, seed=12)
                torch.testing.assert_close(sampled, labels[:, None].expand_as(sampled), rtol=1e-5, atol=1e-5)

    def test_unknown_prediction_type_is_not_silently_treated_as_epsilon(self):
        with self.assertRaisesRegex(ValueError, 'prediction'):
            subject.make_model(dict(config_fixture(), prediction_type='not_supported'), normalizer_fixture())

    def test_velocity_space_training_noises_interval_velocities_and_rejects_partial_futures(self):
        cfg = dict(config_fixture(), prediction_type='v_prediction', trajectory_space='velocity')
        model = subject.make_model(cfg, normalizer_fixture())
        self.assertEqual(getattr(model, 'trajectory_space', None), 'velocity')
        condition = condition_fixture()
        positions = torch.randn(2, 30, 2)
        expected = (positions-torch.cat((condition['target_history'][:, -1:, :2], positions[:, :-1]), dim=1))/.2
        t, noise = torch.tensor([0, 7]), torch.randn_like(positions)
        bar = model.alpha_bars[t, None, None]
        v = bar.sqrt()*noise-(1-bar).sqrt()*expected
        with mock.patch.object(model, 'q_sample', wraps=model.q_sample) as noising:
            with mock.patch.object(model.denoiser, 'forward', return_value=v):
                self.assertAlmostEqual(float(model.training_loss(condition, positions, t=t, noise=noise)), 0., places=6)
            torch.testing.assert_close(noising.call_args[0][0], expected)
        mask = torch.ones(2, 30, dtype=torch.bool)
        mask[:, -1] = False
        with self.assertRaisesRegex(ValueError, 'complete|mask'):
            model.training_loss(condition, positions, mask)

    def test_velocity_oracle_sampling_returns_integrated_positions_in_all_sample_axes(self):
        cfg = dict(config_fixture(), prediction_type='v_prediction', trajectory_space='velocity')
        model = subject.make_model(cfg, normalizer_fixture())
        self.assertEqual(getattr(model, 'trajectory_space', None), 'velocity')
        condition = condition_fixture()
        velocity = torch.randn(2, 30, 2)
        positions = condition['target_history'][:, -1:, :2]+torch.cumsum(velocity*.2, dim=1)
        def output(noisy, time, context):
            bar = model.alpha_bars[time, None, None]
            truth = velocity[context[:, 0].long()]
            noise = (noisy-bar.sqrt()*truth)/(1-bar).sqrt()
            return bar.sqrt()*noise-(1-bar).sqrt()*truth
        with mock.patch.object(model.denoiser, 'encode_condition', return_value=torch.arange(2, dtype=torch.float32)[:, None]):
            with mock.patch.object(model.denoiser, 'predict_noise', side_effect=output):
                for method, steps in [('ddim', 4), ('ddpm', 8)]:
                    sampled = model.sample(condition, num_samples=3, method=method, steps=steps)
                    torch.testing.assert_close(sampled, positions[:, None].expand_as(sampled), rtol=1e-5, atol=1e-5)

    def test_unknown_trajectory_space_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'trajectory|space'):
            subject.make_model(dict(config_fixture(), trajectory_space='unsupported'), normalizer_fixture())


if __name__ == '__main__':
    unittest.main()

"""Known-unit and anchor tests for optional integrated velocity trajectories."""
import importlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'embodied/envs'))
try:
    import torch
except ImportError:
    torch = None
try:
    subject = importlib.import_module('trajectory_codec')
except ImportError:
    subject = None


def fixture():
    normalizer = {'coordinate_frame': 'ego-centric', 'mean': [20., -7., 2., -3., .4, 0., 4.5, 1.8],
                  'std': [10., 4., 3., 2., .7, 1., 1., .5]}
    history = torch.zeros(2, 3, 8)
    history[:, -1, :2] = torch.tensor([[3., -2.], [-1., 4.5]])
    condition = {'target_history': history, 'target_mask': torch.ones(2, 3, dtype=torch.bool)}
    velocity = torch.tensor([[5., -1.], [0., 2.]])[:, None].repeat(1, 30, 1)
    anchor = history[:, -1, :2]*torch.tensor(normalizer['std'][:2])+torch.tensor(normalizer['mean'][:2])
    positions = anchor[:, None]+torch.cumsum(velocity*.2, dim=1)
    positions = (positions-torch.tensor(normalizer['mean'][:2]))/torch.tensor(normalizer['std'][:2])
    return normalizer, condition, velocity, positions


@unittest.skipIf(torch is None, 'PyTorch required')
class TrajectoryCodecTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(subject, 'Trajectory codec is missing')

    def test_position_mode_is_identity_and_adds_no_state_keys(self):
        codec = subject.TrajectoryCodec('position', None)
        _, condition, _, positions = fixture()
        self.assertIs(codec.encode_future(positions, condition), positions)
        samples = positions[:, None].repeat(1, 3, 1, 1)
        self.assertIs(codec.decode_samples(samples, condition), samples)
        self.assertEqual(dict(codec.state_dict()), {})

    def test_known_velocity_units_arbitrary_anchor_and_roundtrip(self):
        norm, condition, velocity, positions = fixture()
        codec = subject.TrajectoryCodec('velocity', .2, norm)
        encoded = codec.encode_future(positions, condition)
        expected = (velocity-torch.tensor(norm['mean'][2:4]))/torch.tensor(norm['std'][2:4])
        torch.testing.assert_close(encoded, expected, rtol=0, atol=1e-5)
        sampled = encoded[:, None].repeat(1, 3, 1, 1)
        decoded = codec.decode_samples(sampled, condition)
        torch.testing.assert_close(decoded, positions[:, None].expand_as(decoded), rtol=0, atol=1e-6)
        self.assertGreater(len(codec.state_dict()), 0)

    def test_sample_axis_integration_is_independent_and_differentiable(self):
        norm, condition, velocity, positions = fixture()
        codec = subject.TrajectoryCodec('velocity', .2, norm)
        encoded = codec.encode_future(positions, condition)
        samples = torch.stack((encoded, encoded+.5), dim=1).detach().requires_grad_()
        decoded = codec.decode_samples(samples, condition)
        shift = torch.arange(1, 31)[None, :, None]*.2*.5*torch.tensor(norm['std'][2:4])/torch.tensor(norm['std'][:2])
        torch.testing.assert_close(decoded[:, 1]-decoded[:, 0], shift.expand(2, -1, -1), rtol=1e-5, atol=1e-6)
        decoded.sum().backward()
        self.assertTrue(torch.isfinite(samples.grad).all())
        self.assertGreater(float(samples.grad.abs().sum()), 0.)

    def test_invalid_config_and_missing_or_nonfinite_anchor_are_rejected(self):
        norm, condition, _, positions = fixture()
        for space, dt, normalizer in [('unknown', .2, norm), ('velocity', 0., norm),
                                      ('velocity', float('nan'), norm), ('velocity', .2, None)]:
            with self.assertRaises(ValueError):
                subject.TrajectoryCodec(space, dt, normalizer)
        codec = subject.TrajectoryCodec('velocity', .2, norm)
        condition['target_mask'][:, -1] = False
        with self.assertRaisesRegex(ValueError, 'anchor'):
            codec.encode_future(positions, condition)
        condition['target_mask'][:, -1] = True
        condition['target_history'][0, -1, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'anchor'):
            codec.decode_samples(positions[:, None], condition)


if __name__ == '__main__':
    unittest.main()

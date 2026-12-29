import math
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_onsite.models import EgoState, Obstacle
from python_onsite.simulation_session import SimulationFrame
from traffic_ppo.history import TrafficHistory


def frame(t, *cars):
    return SimulationFrame(EgoState(0, 0, 0, 5), [
        Obstacle(actor, x, 0., 0., 4., 4.5, 1.8) for actor, x in cars
    ], t, .1 * t)


class TrafficHistoryTests(unittest.TestCase):
    def test_selected_id_follows_its_own_history_even_outside_top_k(self):
        history = TrafficHistory(2)
        history.push(frame(0, (10, 1), (20, 3), (30, 9)))
        history.push(frame(1, (30, 6), (10, 3)))
        obs = history.push(frame(2, (30, 2), (20, 2), (10, 4)))
        np.testing.assert_array_equal(obs.actor_ids, [20, 30])
        np.testing.assert_array_equal(obs.valid[1, -3:], [True, False, True])
        np.testing.assert_allclose(obs.tracks[1, -3:, 0], [.03, 0, .02])
        np.testing.assert_allclose(obs.tracks[2, -3:, 0], [.09, .06, .02])
        self.assertFalse(obs.tracks[~obs.valid].any())
        self.assertEqual(obs.valid[0].sum(), 3)

    def test_window_slides_without_mutating_rollout_and_reset_clears_ids(self):
        history = TrafficHistory(2)
        first = history.push(frame(0, (1, 3)))
        for t in range(1, 24):
            last = history.push(frame(t, (1, 3 + t)))
        self.assertEqual(last.tracks.shape, (3, 21, 11))
        np.testing.assert_allclose(last.tracks[1, [0, -1], 0], [.06, .26])
        self.assertEqual(first.valid.sum(), 2)
        self.assertFalse(last.valid[2].any())
        with self.assertRaises(ValueError):
            history.push(frame(23))
        history.reset()
        obs = history.push(frame(1))
        self.assertEqual(obs.valid.sum(), 1)
        np.testing.assert_array_equal(obs.actor_ids, [-1, -1])

    def test_current_ego_coordinates_and_controllability(self):
        history = TrafficHistory(2)
        f = frame(10, (11, 1), (12, 5))
        f.ego.yaw = math.pi / 2
        obs = history.push(f, controllable={12})
        np.testing.assert_array_equal(obs.actor_ids, [12, -1])
        np.testing.assert_allclose(obs.tracks[1, -1, :4], [0., -.05, 0., -.4], atol=1e-7)
        np.testing.assert_allclose(obs.tracks[0, -1, :4], [0., 0., .5, 0.], atol=1e-7)
        with self.assertRaises(ValueError):
            history.push(frame(11, (11, float('nan'))))

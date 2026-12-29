"""SUMO actor ownership, style persistence, and pre-action acceleration estimates."""
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python_onsite.background_driving import STYLE_PARAMETERS
from python_onsite.rl_env import NanhuCosimEnv
from python_onsite.simulation_session import CarlaSession
from python_onsite.sumo_session import SumoSession


class BackgroundDrivingTest(unittest.TestCase):
    def setUp(self):
        self.vehicle = vehicle = Mock()
        vehicle.getIDList.return_value = ['npc', 'ego_shadow']
        vehicle.getSpeed.side_effect = {'npc': 4., 'lead': 2.}.__getitem__
        vehicle.getAllowedSpeed.return_value = 5.
        vehicle.getAccel.return_value = 2.
        vehicle.getImperfection.return_value = .4
        vehicle.getLeader.return_value = ('lead', 3.1)
        vehicle.getApparentDecel.return_value = 4.
        vehicle.getFollowSpeed.return_value = 3.9
        self.session = CarlaSession(SimpleNamespace(dt=.1), None)
        self.session.sync = SimpleNamespace(sumo2carla_ids={'npc': 14},
                                            carla2sumo_ids={23: 'ego_shadow'})
        self.session.traci = SimpleNamespace(vehicle=vehicle)

    def test_carla_only_owns_sumo_mirrors(self):
        for invalid in (23, 99):
            self.assertFalse(self.session.set_background_style(invalid, 'normal'))
            self.assertIsNone(self.session.natural_acceleration(invalid))
            self.assertFalse(self.session.command_background_acceleration(invalid, 1.))
            self.assertFalse(self.session.release_background(invalid))
        self.assertEqual(self.vehicle.mock_calls, [])
        self.assertTrue(self.session.set_background_style(14, 'hesitant'))
        self.vehicle.setTau.assert_called_once_with('npc', STYLE_PARAMETERS['hesitant'][0])
        self.vehicle.setImperfection.assert_called_once_with('npc', STYLE_PARAMETERS['hesitant'][1])
        self.assertTrue(self.session.command_background_acceleration(14, -1.))
        self.vehicle.setAcceleration.assert_called_once_with('npc', -1., .1)
        self.assertTrue(self.session.release_background(14))
        self.vehicle.setSpeed.assert_called_once_with('npc', -1.)
        self.vehicle.setSpeedMode.assert_not_called()
        self.vehicle.setLaneChangeMode.assert_not_called()
        self.vehicle.getIDList.return_value = []
        self.assertFalse(self.session.release_background(14))
        self.assertIsNone(self.session.natural_acceleration(14))
        with self.assertRaises(ValueError):
            self.session.set_background_style(14, 'invented')

    def test_follow_speed_limit_and_missing_data(self):
        self.assertAlmostEqual(self.session.natural_acceleration(14), -1.4)
        self.vehicle.getFollowSpeed.assert_called_once_with('npc', 4., 3.1, 2., 4., 'lead')
        self.vehicle.getFollowSpeed.return_value = float('nan')
        self.assertIsNone(self.session.natural_acceleration(14))
        self.vehicle.getLeader.return_value = ('', -1.)
        self.assertAlmostEqual(self.session.natural_acceleration(14), 1.6)
        self.vehicle.getLeader.return_value = None
        self.vehicle.getAllowedSpeed.return_value = 4.05
        self.assertAlmostEqual(self.session.natural_acceleration(14), .1)
        self.vehicle.getAllowedSpeed.return_value = -1073741824.
        self.assertIsNone(self.session.natural_acceleration(14))
        self.vehicle.getAcceleration.assert_not_called()
        self.vehicle.getSpeedWithoutTraCI.assert_not_called()

    def test_sumo_release_outside_visibility(self):
        session = SumoSession(SimpleNamespace(dt=.1), None)
        session.connection = SimpleNamespace(vehicle=self.vehicle)
        session.sumo_ids = {}
        session.actor_ids = {'npc': 7, 'departed': 8}
        self.assertIsNone(session.natural_acceleration(7))
        self.assertFalse(session.set_background_style(7, 'passive'))
        self.assertTrue(session.release_background(7))
        self.assertFalse(session.release_background(8))
        self.vehicle.setSpeed.assert_called_once_with('npc', -1.)


@unittest.skipUnless(os.environ.get('SUMO_HOME') or shutil.which('sumo'), 'requires SUMO')
class RealSumoDrivingTest(unittest.TestCase):
    def test_style_is_local_and_braking_does_not_replace_the_baseline(self):
        with NanhuCosimEnv(dict(backend='sumo', start_scene=401, max_steps=6)) as env:
            env.reset(seed=282)
            session = env._session
            vehicle = session.connection.vehicle
            actor = session.actor_ids['npc_005']
            name = session.sumo_ids[actor]
            sibling = 'npc_006'  # same SUV vType
            original = vehicle.getTau(sibling), vehicle.getImperfection(sibling)
            mode = vehicle.getSpeedMode(name)
            self.assertEqual(len(set(STYLE_PARAMETERS.values())), 6)
            for style, params in STYLE_PARAMETERS.items():
                self.assertTrue(session.set_background_style(actor, style))
                self.assertEqual((vehicle.getTau(name), vehicle.getImperfection(name)), params)
                self.assertEqual((vehicle.getTau(sibling), vehicle.getImperfection(sibling)), original)
            self.assertTrue(session.set_background_style(actor, 'aggressive'))
            for _ in range(2):
                base = session.natural_acceleration(actor)
                self.assertGreater(base, 1.)
                requested = base - 2.2
                self.assertTrue(session.command_background_acceleration(actor, requested))
                env.step([.5])
                self.assertAlmostEqual(vehicle.getAcceleration(name), requested, places=4)
            self.assertTrue(session.release_background(actor))
            env.step([.5])
            self.assertGreater(vehicle.getAcceleration(name), 0.)
            self.assertEqual(vehicle.getSpeedMode(name), mode)
            self.assertEqual(vehicle.getTau(name), STYLE_PARAMETERS['aggressive'][0])

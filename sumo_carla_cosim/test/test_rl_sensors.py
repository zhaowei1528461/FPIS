import threading
import types
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def collision(frame):
    return types.SimpleNamespace(frame=frame,timestamp=frame*.1,
        other_actor=types.SimpleNamespace(id=0,type_id='static.unknown'),
        normal_impulse=types.SimpleNamespace(x=1,y=0,z=0))


class SensorFenceTests(unittest.TestCase):
    def test_missing_exact_imu_frame_times_out_even_if_later_frame_arrived(self):
        from python_onsite.rl_sensors import FrameFence
        fence=FrameFence();fence.record(types.SimpleNamespace(frame=2))
        with self.assertRaisesRegex(RuntimeError,'timeout'):fence.wait(1,.01)
        fence.wait(2,.01);fence.close()
        with self.assertRaisesRegex(RuntimeError,'closed'):fence.wait(2,.01)

    def test_collision_arriving_during_terminal_grace_is_included(self):
        from python_onsite.rl_sensors import SynchronizedCollisionRecorder
        recorder=SynchronizedCollisionRecorder();recorder.arm(0)
        timer=threading.Timer(.01,lambda:recorder.record(collision(1)));timer.start()
        try:self.assertTrue(recorder.finalize(1,grace=.05))
        finally:timer.join()
        self.assertEqual(recorder.finalized_frame,1)

    def test_late_collision_marks_error_instead_of_silent_reward_rewrite(self):
        from python_onsite.rl_sensors import SynchronizedCollisionRecorder
        recorder=SynchronizedCollisionRecorder();recorder.arm(0)
        self.assertFalse(recorder.finalize(1))
        recorder.record(collision(1))
        with self.assertRaisesRegex(RuntimeError,'episode data is invalid'):recorder.check_late()

    def test_initialization_contacts_do_not_become_late_driving_errors(self):
        from python_onsite.rl_sensors import SynchronizedCollisionRecorder
        recorder=SynchronizedCollisionRecorder();recorder.arm(10);recorder.finalize(11)
        recorder.record(collision(10));recorder.check_late()
        self.assertEqual(len(recorder.initialization_events),1)

    def test_late_initialization_vehicle_contact_invalidates_close_checks(self):
        from python_onsite.rl_sensors import SynchronizedCollisionRecorder
        recorder=SynchronizedCollisionRecorder();recorder.arm(10);recorder.finalize(11)
        event=collision(10);event.other_actor.type_id='vehicle.test';event.other_actor.id=3
        recorder.record(event)
        with self.assertRaisesRegex(RuntimeError,'episode data is invalid'):recorder.check_late()

from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


class PolicyTimingDisplayTests(unittest.TestCase):
    def buffer(self):
        from python_onsite.telemetry import TelemetryBuffer
        buffer=TelemetryBuffer(history_limit=600)
        buffer.reset(dict(points=[]),7)
        return buffer

    @staticmethod
    def snapshot(frame,time_s,previous=None):
        return dict(time_s=time_s,transition_frame=frame,planning_frame=previous,
                    ego=dict(x=1,y=2,speed_mps=3),steering=dict(command_deg=0),target_speed_mps=3)

    @staticmethod
    def packet(frame,time_s,episode=7):
        return dict(duration_ms=12.5,batch_size=2,phase='train',input_frame=frame,
                    time_s=time_s,episode_id=episode)

    def test_current_measurement_follows_its_executed_action_and_frame(self):
        buffer=self.buffer();buffer.update(self.snapshot(100,0))
        self.assertTrue(buffer.record_policy_timing(self.packet(100,0)))
        self.assertEqual(buffer.state()['policy_inference']['input_frame'],100)
        buffer.update(self.snapshot(101,.1,100))
        self.assertEqual(buffer.state()['policy_inference']['input_frame'],100)
        self.assertTrue(buffer.record_policy_timing(self.packet(101,.1)))
        buffer.update(self.snapshot(102,.2,101));buffer.finish('goal')
        self.assertEqual(buffer.state()['policy_inference']['input_frame'],101)
        self.assertEqual(len(buffer.state()['inference_history']),2)

    def test_stale_frame_or_episode_is_rejected_and_reset_clears_history(self):
        buffer=self.buffer();buffer.update(self.snapshot(100,0))
        self.assertFalse(buffer.record_policy_timing(self.packet(99,0)))
        self.assertFalse(buffer.record_policy_timing(self.packet(100,0,episode=6)))
        self.assertTrue(buffer.record_policy_timing(self.packet(100,0)))
        buffer.reset(dict(points=[]),8)
        self.assertIsNone(buffer.state()['policy_inference'])
        self.assertEqual(buffer.state()['inference_history'],[])
        buffer.update(self.snapshot(200,0))
        self.assertFalse(buffer.record_policy_timing(self.packet(200,0,episode=7)))

    def test_fast_frames_keep_thirty_seconds_with_bounded_display_history(self):
        buffer=self.buffer()
        for i in range(4000):
            buffer.update(self.snapshot(i,i*.01,i-1))
            self.assertTrue(buffer.record_policy_timing(self.packet(i,i*.01)))
        data=buffer.state()['inference_history']
        self.assertLessEqual(len(data),600)
        self.assertGreater(data[-1]['time_s']-data[0]['time_s'],29.5)
        self.assertEqual(buffer.state()['policy_inference']['input_frame'],3999)

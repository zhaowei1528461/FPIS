import unittest
from types import SimpleNamespace

from ros_input import read_global_info


def imu(latitude=30.51456575, longitude=114.331905, heading=135.0):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1796700000, nanosec=125000000)),
        orientation=SimpleNamespace(w=8.5),
        angular_velocity=SimpleNamespace(x=10.875),
        orientation_covariance=[latitude, longitude, heading, 0, 0, 0, 0, 0, 0],
    )


class RosInputTests(unittest.TestCase):
    def test_legacy_imu_uses_published_gps_heading_and_speed_fields(self):
        result = read_global_info(imu(), speed_scale=1, heading_offset_deg=0)
        self.assertEqual(result, {
            "timestamp": 1796700000125,
            "position": {"latitude": 30.51456575, "longitude": 114.331905},
            "motion": {"speed": 8.5, "heading": 135.0, "steering_angle": 10.875},
        })

    def test_uninitialized_coordinates_and_header_are_discarded(self):
        self.assertIsNone(read_global_info(imu(0, 0), 1, 0))
        message = imu()
        message.header.stamp.sec = 0
        self.assertIsNone(read_global_info(message, 1, 0))

from platform_core import ProtocolError, integer, number, point


def read_global_info(message, speed_scale, heading_offset_deg):
    """Decode the project's existing custom use of sensor_msgs/Imu."""
    try:
        stamp = message.header.stamp
        seconds = integer(stamp.sec, "ROS2 header seconds", 1, 2**32 - 1)
        ns = integer(stamp.nanosec, "ROS2 header nanoseconds", 0, 999_999_999)
        latitude, longitude, heading = message.orientation_covariance[:3]
        position = point({"latitude": latitude, "longitude": longitude})
        if latitude == 0 and longitude == 0:
            return None
        return {
            "timestamp": seconds * 1000 + ns // 1_000_000,
            "position": position,
            "motion": {
                "speed": number(message.orientation.w * speed_scale, "speed", 0),
                "heading": (number(heading, "heading", 0, 360) + heading_offset_deg) % 360,
                "steering_angle": number(message.angular_velocity.x, "steering angle"),
            },
        }
    except (ProtocolError, TypeError, AttributeError, ValueError):
        return None


class RosInput:
    mode = "ros2"

    def __init__(self, topic, speed_scale, heading_offset_deg):
        import rclpy
        from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
        from sensor_msgs.msg import Imu

        self.rclpy = rclpy
        self.last = None
        self.speed_scale = speed_scale
        self.heading_offset_deg = heading_offset_deg
        rclpy.init()
        self.node = rclpy.create_node("nanhu_vehicle_agent")
        qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=1,
                         reliability=QoSReliabilityPolicy.BEST_EFFORT)
        self.subscription = self.node.create_subscription(Imu, topic, self.receive, qos)

    def receive(self, message):
        self.last = read_global_info(message, self.speed_scale, self.heading_offset_deg)

    def sample(self, elapsed):
        self.rclpy.spin_once(self.node, timeout_sec=0)
        return self.last

    def finished(self, elapsed):
        return False

    def close(self):
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()

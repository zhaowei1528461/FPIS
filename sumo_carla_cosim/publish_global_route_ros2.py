"""Optional ROS2 nav_msgs/Path adapter; does not tick CARLA or control a car."""
import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route',type=Path,required=True)
    parser.add_argument('--topic',default='/planning/global_route')
    args,ros_args = parser.parse_known_args()
    route = json.loads(args.route.read_text(encoding='utf-8'))
    if route.get('schema_version')!='global_path/1.0' or route.get('coordinate_frame',{}).get('name')!='map':
        raise ValueError('Expected global_path/1.0 in the right-handed map frame')
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
    from nav_msgs.msg import Path as PathMessage
    from geometry_msgs.msg import PoseStamped
    rclpy.init(args=ros_args)
    node = Node('xodr_global_route_publisher')
    qos = QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)
    publisher = node.create_publisher(PathMessage,args.topic,qos)
    message = PathMessage()
    message.header.frame_id = 'map'
    for point in route['points']:
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x,pose.pose.position.y,pose.pose.position.z = point['x'],point['y'],point['z']
        pose.pose.orientation.z = math.sin(point['yaw']/2)
        pose.pose.orientation.w = math.cos(point['yaw']/2)
        message.poses.append(pose)
    def publish():
        message.header.stamp = node.get_clock().now().to_msg()
        for pose in message.poses:
            pose.header.stamp = message.header.stamp
        publisher.publish(message)
    timer = node.create_timer(1.0,publish)
    node.get_logger().info('Publishing %d map-frame poses on %s' % (len(message.poses),args.topic))
    try:
        publish()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__=='__main__':
    main()

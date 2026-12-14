from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("hand_driver"), "config", "hand_driver.yaml")
    return LaunchDescription([
        Node(package="hand_driver", executable="hand_driver_node", name="hand_driver",
             parameters=[cfg], output="screen", namespace="hand"),
    ])

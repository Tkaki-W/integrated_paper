from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package="palpation_planner", executable="planner_node", name="grasp_planner", output="screen"),
    ])

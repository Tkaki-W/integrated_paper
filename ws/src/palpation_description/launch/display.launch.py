"""ロボットモデルを rviz に出して、スライダーで関節を動かす（実機なしで形と tf を確かめる）

  ros2 launch palpation_description display.launch.py
  ros2 launch palpation_description display.launch.py hand:=true   # ハンドの実機（hand_driver の /hand/joint_states）を映す
                                                                     #   アームの関節は 0 のまま
  ros2 launch palpation_description display.launch.py hand:=true teleop:=true
                                                                     # スライダーで実機のハンドを動かす（/hand/joint_command へ送る）
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("palpation_description")
    xacro_file = PathJoinSubstitution([pkg, "urdf", "palpation_robot.urdf.xacro"])
    extrinsics = LaunchConfiguration("extrinsics")
    robot_description = ParameterValue(
        Command(["xacro ", xacro_file, " extrinsics:=", extrinsics]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument("hand", default_value="false", description="true: ハンドの実機の関節を映す（スライダーは出さない）"),
        DeclareLaunchArgument("teleop", default_value="false", description="true: スライダーで実機のハンドを動かす（hand:=true と一緒に）"),
        DeclareLaunchArgument("extrinsics", default_value=PathJoinSubstitution([pkg, "config", "extrinsics.yaml"])),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": robot_description}]),
        Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui",
             condition=UnlessCondition(LaunchConfiguration("hand"))),
        # スライダーの値を、モデルではなく実機のハンドへ送る
        Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui",
             remappings=[("/joint_states", "/hand/joint_command")],
             condition=IfCondition(LaunchConfiguration("teleop"))),
        # 実機のハンドの関節を受け取り、足りないアームの関節は 0 で埋めて /joint_states に出す
        Node(package="joint_state_publisher", executable="joint_state_publisher",
             parameters=[{"source_list": ["/hand/joint_states"]}],
             condition=IfCondition(LaunchConfiguration("hand"))),
        Node(package="rviz2", executable="rviz2",
             arguments=["-d", PathJoinSubstitution([pkg, "rviz", "display.rviz"])]),
    ])

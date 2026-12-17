"""xArm7 ＋ ハンド ＋ D405 を MoveIt 2 で動かす（rviz で目標を動かして Plan → Execute）

  ros2 launch palpation_moveit_config moveit.launch.py              # にせ物のアーム（実機なし）
  （ハンドの実機の指の形も映したいときは、別のターミナルで hand_driver を起動しておく）

中で動くもの
  ros2_control_node … アームの「にせ物のドライバ」＋ コントローラ（軌道を受け取って関節を動かす）
  joint_state_publisher … アームの関節（/arm/joint_states）とハンドの関節（/hand/joint_states）を
                          1 つにまとめて /joint_states に出す（ハンドが無ければ指は 0）
  robot_state_publisher … 関節の角度 → tf
  move_group … MoveIt 本体（逆運動学・ぶつかりチェック・軌道の計画・実行）
  rviz2 … MotionPlanning パネル
  scene_node … 机と腕ファントムを置く（config/scene.yaml。置いたら終わる）
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    desc = get_package_share_directory("palpation_description")
    pkg = get_package_share_directory("palpation_moveit_config")

    moveit_config = (
        MoveItConfigsBuilder("palpation_robot", package_name="palpation_moveit_config")
        .robot_description(
            file_path=os.path.join(desc, "urdf", "palpation_robot.urdf.xacro"),
            # アームのドライバを「にせ物」にする（実機につなぐときは UFRobotSystemHardware と robot_ip）
            mappings={"ros2_control_plugin": "uf_robot_hardware/UFRobotFakeSystemHardware"})
        .robot_description_semantic(file_path="config/palpation_robot.srdf")
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .joint_limits(file_path="config/joint_limits.yaml")
        .trajectory_execution(file_path="config/moveit_controllers.yaml")
        .planning_pipelines(pipelines=["ompl"])
        .to_moveit_configs()
    )
    controllers_yaml = os.path.join(
        get_package_share_directory("xarm_controller"), "config", "xarm7_controllers.yaml")

    return LaunchDescription([
        Node(package="controller_manager", executable="ros2_control_node", output="screen",
             parameters=[moveit_config.robot_description, controllers_yaml],
             # アームの関節は /arm/joint_states に出して、下の joint_state_publisher でハンドと合わせる
             remappings=[("/joint_states", "/arm/joint_states")]),
        Node(package="controller_manager", executable="spawner",
             arguments=["joint_state_broadcaster", "xarm7_traj_controller"]),
        Node(package="joint_state_publisher", executable="joint_state_publisher",
             parameters=[{"source_list": ["/arm/joint_states", "/hand/joint_states"], "rate": 50}]),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[moveit_config.robot_description]),
        Node(package="moveit_ros_move_group", executable="move_group", output="screen",
             parameters=[moveit_config.to_dict()]),
        Node(package="rviz2", executable="rviz2",
             arguments=["-d", os.path.join(pkg, "rviz", "moveit.rviz")],
             parameters=[moveit_config.robot_description, moveit_config.robot_description_semantic,
                         moveit_config.robot_description_kinematics, moveit_config.planning_pipelines,
                         moveit_config.joint_limits]),
        Node(package="palpation_moveit_config", executable="scene_node.py", output="screen",
             parameters=[os.path.join(pkg, "config", "scene.yaml")]),
    ])

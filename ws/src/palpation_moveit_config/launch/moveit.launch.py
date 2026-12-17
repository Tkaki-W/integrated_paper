"""xArm7 ＋ ハンド ＋ D405 を MoveIt 2 で動かす（rviz で目標を動かして Plan → Execute）

  ふだんは bringup から起動する（カメラ・ハンドと一緒に）:
    ros2 launch palpation_bringup bringup.launch.py arm:=true robot_ip:=192.168.1.211
  アームと MoveIt だけ試すとき:
    ros2 launch palpation_moveit_config moveit.launch.py                          # にせ物のアーム（実機なし）
    ros2 launch palpation_moveit_config moveit.launch.py robot_ip:=192.168.1.211  # 実機のアーム
  octomap:=true でカメラの点群を障害物にする（既定 false ＝ 机だけ）。rviz:=false で rviz を出さない

中で動くもの
  ros2_control_node … アームのドライバ（にせ物 or 実機）＋ コントローラ（軌道を受け取って関節を動かす）
  joint_state_publisher … アームの関節とハンドの関節（/hand/joint_states）を 1 つにまとめて /joint_states に出す
                          （ハンドが無ければ指は 0）
  robot_state_publisher … 関節の角度 → tf
  move_group … MoveIt 本体（逆運動学・ぶつかりチェック・軌道の計画・実行・点群からの Octomap）
  rviz2 … MotionPlanning パネル
  scene_node … 机を置く（config/scene.yaml。置いたら終わる）
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def launch_setup(context):
    robot_ip = LaunchConfiguration("robot_ip").perform(context)
    real = robot_ip != ""          # IP を渡したら実機
    use_octomap = LaunchConfiguration("octomap").perform(context) == "true"
    desc = get_package_share_directory("palpation_description")
    pkg = get_package_share_directory("palpation_moveit_config")

    moveit_config = (
        MoveItConfigsBuilder("palpation_robot", package_name="palpation_moveit_config")
        .robot_description(
            file_path=os.path.join(desc, "urdf", "palpation_robot.urdf.xacro"),
            # アームのドライバ：実機は UFRobotSystemHardware、なければにせ物
            mappings={"robot_ip": robot_ip,
                      "ros2_control_plugin": "uf_robot_hardware/UFRobotSystemHardware" if real
                      else "uf_robot_hardware/UFRobotFakeSystemHardware"})
        .robot_description_semantic(file_path="config/palpation_robot.srdf")
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .joint_limits(file_path="config/joint_limits.yaml")
        .trajectory_execution(file_path="config/moveit_controllers.yaml")
        .sensors_3d(file_path="config/sensors_3d.yaml")
        .planning_pipelines(pipelines=["ompl"])
        .to_moveit_configs()
    )
    if not use_octomap:
        moveit_config.sensors_3d = {}   # センサーの設定を空にすると、点群を読まない（キューブが出ない）
    controllers_yaml = os.path.join(
        get_package_share_directory("xarm_controller"), "config", "xarm7_controllers.yaml")
    octomap = {"octomap_frame": "link_base", "octomap_resolution": 0.01, "max_range": 0.5}

    if real:
        # 実機：ドライバ（xarm_api）の設定も渡す。アームの関節はドライバが /xarm/joint_states に出す
        from uf_ros_lib.uf_robot_utils import generate_robot_api_params
        api = get_package_share_directory("xarm_api")
        robot_params = generate_robot_api_params(
            os.path.join(api, "config", "xarm_params.yaml"),
            os.path.join(api, "config", "xarm_user_params.yaml"), node_name="ufactory_driver")
        control = Node(package="controller_manager", executable="ros2_control_node", output="screen",
                       parameters=[moveit_config.robot_description, controllers_yaml, robot_params, {"update_rate": 50}])
        spawn = ["xarm7_traj_controller"]
        arm_js = "/xarm/joint_states"
    else:
        # にせ物：アームの関節は joint_state_broadcaster が出す。/arm/joint_states に付け替えてハンドと合わせる
        control = Node(package="controller_manager", executable="ros2_control_node", output="screen",
                       parameters=[moveit_config.robot_description, controllers_yaml],
                       remappings=[("/joint_states", "/arm/joint_states")])
        spawn = ["joint_state_broadcaster", "xarm7_traj_controller"]
        arm_js = "/arm/joint_states"

    return [
        control,
        Node(package="controller_manager", executable="spawner", arguments=spawn),
        Node(package="joint_state_publisher", executable="joint_state_publisher",
             parameters=[{"source_list": [arm_js, "/hand/joint_states"], "rate": 50}]),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[moveit_config.robot_description]),
        Node(package="moveit_ros_move_group", executable="move_group", output="screen",
             parameters=[moveit_config.to_dict(), octomap]),
        Node(package="rviz2", executable="rviz2", condition=IfCondition(LaunchConfiguration("rviz")),
             arguments=["-d", os.path.join(pkg, "rviz", "moveit.rviz")],
             parameters=[moveit_config.robot_description, moveit_config.robot_description_semantic,
                         moveit_config.robot_description_kinematics, moveit_config.planning_pipelines,
                         moveit_config.joint_limits]),
        Node(package="palpation_moveit_config", executable="scene_node.py", output="screen",
             parameters=[os.path.join(pkg, "config", "scene.yaml")]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot_ip", default_value="",
                              description="xArm の IP（空ならにせ物のアーム）。研究室の xArm は 192.168.1.211"),
        DeclareLaunchArgument("octomap", default_value="false",
                              description="false にするとカメラの点群（Octomap）を使わず、机だけを障害物にする"),
        DeclareLaunchArgument("rviz", default_value="true", description="MoveIt 版の rviz を出すか"),
        OpaqueFunction(function=launch_setup),
    ])

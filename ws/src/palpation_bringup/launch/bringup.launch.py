"""カメラ・計測・計画・ハンド・（アーム＋MoveIt）・rviz をまとめて起動する（ターミナル1つで済む）

  ros2 launch palpation_bringup bringup.launch.py                                   # アームなし（WSL。Windows で rs_sender.py を動かしておく）
  ros2 launch palpation_bringup bringup.launch.py arm:=true robot_ip:=192.168.1.211 # アームあり（実機）
  ros2 launch palpation_bringup bringup.launch.py arm:=true                         # にせ物のアームで MoveIt を試す
  ros2 launch palpation_bringup bringup.launch.py driver:=official                  # ネイティブ Ubuntu
  ros2 launch palpation_bringup bringup.launch.py hand:=false                       # ハンドなし（カメラと計算だけ試す）
  ros2 launch palpation_bringup bringup.launch.py teleop:=true                      # rviz のスライダーで実機のハンドを動かす（アームなしのとき）
  司令塔は別のターミナルで  ros2 run palpation_task task_node（Enter で進むので launch には入れない）

ロボットのモデルと tf（robot_state_publisher）は、どの組み合わせでも 1 つだけ起動する
  arm:=true  → palpation_moveit_config の moveit.launch.py（アームのドライバ・MoveIt・MoveIt 版の rviz）
  arm:=false → palpation_description の display.launch.py（モデル・tf・普通の rviz）
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.substitutions import FindPackageShare


def include(pkg, file, condition=None, **args):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare(pkg), "launch", file])),
        launch_arguments=args.items(), condition=condition)


def generate_launch_description():
    arm, rviz = LaunchConfiguration("arm"), LaunchConfiguration("rviz")
    no_arm_with_rviz = IfCondition(PythonExpression(["'", arm, "' != 'true' and '", rviz, "' == 'true'"]))
    return LaunchDescription([
        DeclareLaunchArgument("driver", default_value="tcp", description="tcp（WSL）か official（ネイティブ Ubuntu）"),
        DeclareLaunchArgument("hand", default_value="true", description="ハンドの実機を使うか（起動するとすぐ指が動く）"),
        DeclareLaunchArgument("arm", default_value="false", description="アーム＋MoveIt を起動するか"),
        DeclareLaunchArgument("robot_ip", default_value="", description="arm:=true のとき xArm の IP（空ならにせ物のアーム）"),
        DeclareLaunchArgument("octomap", default_value="false", description="arm:=true のとき、カメラの点群を障害物にするか"),
        DeclareLaunchArgument("rviz", default_value="true", description="rviz を出すか"),
        DeclareLaunchArgument("teleop", default_value="false", description="rviz のスライダーで実機のハンドを動かすか（アームなしのとき）"),
        include("palpation_perception", "perception.launch.py", driver=LaunchConfiguration("driver")),
        include("palpation_planner", "planner.launch.py"),
        include("hand_driver", "hand_driver.launch.py", condition=IfCondition(LaunchConfiguration("hand"))),
        include("palpation_moveit_config", "moveit.launch.py", condition=IfCondition(arm),
                robot_ip=LaunchConfiguration("robot_ip"), octomap=LaunchConfiguration("octomap"), rviz=rviz),
        include("palpation_description", "display.launch.py", condition=no_arm_with_rviz,
                hand=LaunchConfiguration("hand"), teleop=LaunchConfiguration("teleop")),
    ])

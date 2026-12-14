"""カメラ・計測・計画・ハンド・rviz をまとめて起動する（ターミナル1つで済む）

  ros2 launch palpation_bringup bringup.launch.py                  # WSL（Windows で rs_sender.py を動かしておく）
  ros2 launch palpation_bringup bringup.launch.py driver:=official # ネイティブ Ubuntu
  ros2 launch palpation_bringup bringup.launch.py rviz:=false      # rviz なし
  ros2 launch palpation_bringup bringup.launch.py hand:=false      # ハンドなし（カメラと計算だけ試す）
  ros2 launch palpation_bringup bringup.launch.py teleop:=true     # rviz のスライダーで実機のハンドを動かす
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def include(pkg, file, condition=None, **args):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare(pkg), "launch", file])),
        launch_arguments=args.items(), condition=condition)


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("driver", default_value="tcp", description="tcp（WSL）か official（ネイティブ Ubuntu）"),
        DeclareLaunchArgument("hand", default_value="true", description="ハンドの実機を使うか（起動するとすぐ指が動く）"),
        DeclareLaunchArgument("rviz", default_value="true", description="rviz でロボットを表示するか"),
        DeclareLaunchArgument("teleop", default_value="false", description="rviz のスライダーで実機のハンドを動かすか"),
        include("palpation_perception", "perception.launch.py", driver=LaunchConfiguration("driver")),
        include("palpation_planner", "planner.launch.py"),
        include("hand_driver", "hand_driver.launch.py", condition=IfCondition(LaunchConfiguration("hand"))),
        include("palpation_description", "display.launch.py", condition=IfCondition(LaunchConfiguration("rviz")),
                hand=LaunchConfiguration("hand"), teleop=LaunchConfiguration("teleop")),
    ])

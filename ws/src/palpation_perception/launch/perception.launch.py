# D405 と計測ノードを一緒に起動する
#   ネイティブの Ubuntu（公式の realsense2_camera）:
#     ros2 launch palpation_perception perception.launch.py
#   WSL（D405 は Windows で読み、windows/rs_sender.py から TCP で受け取る）:
#     WSL ＋ usbipd で直接読むと画像が切れて使えない
#     ros2 launch palpation_perception perception.launch.py driver:=tcp
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import LaunchConfigurationEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    profile = LaunchConfiguration("profile")
    official = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("realsense2_camera"), "launch", "rs_launch.py")),
        condition=LaunchConfigurationEquals("driver", "official"),
        launch_arguments={
            # 設定: 1280x720 30fps、深度をカラーに位置合わせ、プリセット Default、自動露出
            "depth_module.depth_profile": profile,
            "depth_module.color_profile": profile,
            "enable_color": "true",
            "align_depth.enable": "true",
            "pointcloud.enable": "false",         # 点群は使わない（Octomap を使うときだけ true に）
            "depth_module.visual_preset": "1",
            "depth_module.enable_auto_exposure": "true",
        }.items())
    tcp = Node(package="palpation_perception", executable="rs_tcp_node", name="rs_tcp", output="screen",
               condition=LaunchConfigurationEquals("driver", "tcp"),
               parameters=[{"port": LaunchConfiguration("port")}])
    return LaunchDescription([
        DeclareLaunchArgument("driver", default_value="official", description="official（realsense2_camera）/ tcp（Windows の rs_sender.py から）"),
        DeclareLaunchArgument("profile", default_value="1280x720x30", description="official のとき：幅x高さxfps"),
        DeclareLaunchArgument("port", default_value="5005", description="tcp のとき：待ち受けるポート"),
        official,
        tcp,
        Node(package="palpation_perception", executable="perception_node", name="tumor_perception", output="screen"),
    ])

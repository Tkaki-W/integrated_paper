# 自動触診システム（ROS 2 Jazzy）の開発環境
FROM ros:jazzy
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
      ros-jazzy-desktop ros-jazzy-moveit ros-jazzy-realsense2-camera \
      ros-jazzy-cv-bridge ros-jazzy-vision-msgs ros-jazzy-tf-transformations \
      python3-pip python3-colcon-common-extensions git \
    && rm -rf /var/lib/apt/lists/*
# PyTorch は CPU 版（GPU 版だと +4GB）。YOLO・強化学習（palpation_planner）・xArm SDK と一緒に入れる
#   --ignore-installed: apt で入っている Python パッケージを pip が消そうとして失敗するのを避ける
#   numpy<2: ROS 2 Jazzy（cv_bridge など）は numpy 1 系でビルドされている
RUN pip3 install --break-system-packages --ignore-installed \
      --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
      torch torchvision "numpy<2" ultralytics stable-baselines3 xarm-python-sdk
# 公式 xArm ドライバ（jazzy ブランチ）。途中で失敗しても前の段がキャッシュに残るよう、3段に分ける
WORKDIR /opt/xarm_ws/src
RUN git clone -b jazzy --recursive --depth 1 --shallow-submodules https://github.com/xArm-Developer/xarm_ros2.git \
    && touch xarm_ros2/thirdparty/COLCON_IGNORE   # 古い Gazebo 用のプラグインで Jazzy ではビルドできない
WORKDIR /opt/xarm_ws
RUN apt-get update && . /opt/ros/jazzy/setup.sh \
    && rosdep update --rosdistro jazzy \
    && rosdep install --from-paths src --ignore-src -y --rosdistro jazzy \
    && rm -rf /var/lib/apt/lists/*
# 使う分だけビルド（ドライバ・モデル・MoveIt 設定）。WSL のメモリ不足を避けて並列は 2 まで
RUN . /opt/ros/jazzy/setup.sh \
    && MAKEFLAGS="-j2" colcon build --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=Release \
         --packages-up-to xarm_api xarm_description xarm_moveit_config xarm_planner
RUN echo "source /opt/ros/jazzy/setup.bash && source /opt/xarm_ws/install/setup.bash" >> /root/.bashrc
# 後から足したもの（上の層のキャッシュを使えるよう最後に置く）
# joint_state_publisher_gui: rviz でスライダーで関節を動かす（palpation_description の display.launch.py）
RUN apt-get update && apt-get install -y --no-install-recommends       ros-jazzy-joint-state-publisher-gui ros-jazzy-xacro fonts-noto-cjk &&     rm -rf /var/lib/apt/lists/*
# 自分のワークスペースもターミナルを開くたびに自動で読む（ビルド前でエラーにならないよう、あるときだけ）
RUN echo '[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash' >> /root/.bashrc
WORKDIR /ws

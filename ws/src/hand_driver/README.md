# hand_driver

`統合/hand_cpp/MotionPlayerGs2dC`（Windows の C++）を ROS 2 のノードにしたもの。
Python との TCP（RLBridge）はやめて、ROS 2 のサービス・アクションで直接受ける。

| 元のファイル | ここ |
|---|---|
| WindowsSerial.hpp | include/hand_driver/serial_port.hpp（Linux の termios） |
| Gs2dCommand.hpp・Instruction.hpp | include/hand_driver/gs2d_protocol.hpp（中身は同じ） |
| Robot.hpp・Motion.cpp の tummiPartial | include/hand_driver/hand_robot.hpp |
| MotionPlayerGs2dC.cpp（モード 2）・devices/hand.py | src/hand_driver_node.cpp |
| Motion.cpp の extTumamiMotion・fiveTypePalpation（DEMO_MODE 2・1） | config/motions/*.yaml（動きをデータにした） |
| エンコーダの CSV | `ros2 bag record /hand/joint_states` で代わりに記録 |

移していないもの（使っていない）: RL_TRAINING_MODE 1、ゲルの触覚センサ（UDP → SensorCSV）、エンコーダの CSV

DEMO_MODE の代わり: config/hand_driver.yaml の `startup_motion` に動きの名前を書くと、起動したときに再生する。
動きは config/motions/ に YAML で書く（新しい動きはファイルを足すだけ。C++ のビルドし直しはいらない）

## 動かす

1. ハンドの USB を WSL に渡す（Windows の PowerShell を管理者で）
   ```
   usbipd list                       # ハンドの BUSID を探す（USB Serial など）
   usbipd bind --busid <BUSID>       # 初回だけ
   usbipd attach --wsl --busid <BUSID>
   ```
   WSL で `ls /dev/ttyUSB* /dev/ttyACM*` に出れば OK。名前が違えば config/hand_driver.yaml の port を直す
2. コンテナの中で
   ```
   cd /ws && colcon build --symlink-install && source install/setup.bash
   ros2 launch hand_driver hand_driver.launch.py
   ```
   起動するとすぐ指が初期位置へ動く
3. 別のターミナルで（`docker compose exec ros bash` で同じコンテナに入る）
   ```
   source /ws/install/setup.bash
   ros2 topic echo /hand/joint_states
   ros2 service call /hand/set_stance palpation_interfaces/srv/SetStance "{slide: 5, slide_pad: 5, roll: 0}"
   ros2 service call /hand/lift_fingers palpation_interfaces/srv/LiftFingers "{deg: 15}"
   ros2 action send_goal --feedback /hand/pinch palpation_interfaces/action/Pinch "{}"
   ros2 service call /hand/play_motion palpation_interfaces/srv/PlayMotion "{name: five_type_palpation}"
   ```
4. 関節を1つずつ動かす：`/hand/joint_command`（sensor_msgs/JointState、URDF の名前と単位）。
   rviz のスライダーで動かすなら `ros2 launch palpation_bringup bringup.launch.py teleop:=true`

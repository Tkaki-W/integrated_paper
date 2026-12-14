# palpation_perception（計測ノード）

卒論の `統合/devices/camera/` を ROS 2 にしたもの。D405 は自分で開かず、トピックで画像を受ける
（ネイティブ Ubuntu は公式の `realsense2_camera`、WSL は `rs_tcp_node`。上の README の「カメラ」）。

| 元 | ここ |
|---|---|
| camera.py の Camera | camera_core.py（ほぼそのまま。D405 の代わりに RosFrames を受け取る）|
| d405.py の D405Camera | ros_frames.py（トピックを受けて、n 枚の深度を中央値で合成）|
| d405.py の計算（pixel_to_point など） | frames.py（そのまま）|
| rgb_detect.py・depth_shape.py | そのまま（import だけ直した）|
| config.py の計測の部分 | config.py |
| models/yolo_obb.pt | models/yolo_obb.pt |

座標: 中の計算は「計測座標」（X 右・Y 上・Z カメラ側 [mm]）のまま。返事は ROS の光学フレーム（x 右・y 下・z 前 [m]）。

## 動かす
```
ros2 launch palpation_perception perception.launch.py driver:=tcp   # WSL（先に Windows で rs_sender.py）
ros2 service call /find_tumor palpation_interfaces/srv/FindTumor "{n_avg: 5, n_yolo: 1}"
ros2 run rqt_image_view rqt_image_view /debug_image      # 検出の楕円を見る
```
**最初に確かめること**: find_tumor の center.z（距離 [m]）が、定規で測った距離と合うか。
10 倍ずれていたら、深度画像の単位が違うので `depth_unit_m` を 0.0001 にする
（`ros2 run palpation_perception perception_node --ros-args -p depth_unit_m:=0.0001`）。

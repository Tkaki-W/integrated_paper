# 統合_ROS：自動触診システムの ROS 2（Jazzy）版

卒論の `統合/`（main.py ほか）と同じ動きを、ROS 2 のノードに分けたもの。
構成は `node_graph.png`（＝ docs/1_overall.png）。くわしい図は `docs/`：
1 全体の構成、2 司令塔の流れ、3 srv・action の中身、4 tf の木と関節、5 launch と毎回の手順、6 ノードの中の計算

## フォルダ
```
統合_ROS/
  docker/                  Dockerfile・compose.yaml（WSL の Ubuntu の中の Docker Engine で動かす）
  docs/                    システムの図（PNG）
  windows/rs_sender.py     WSL のとき D405 を Windows で読んで TCP で送る
  ws/src/
    palpation_interfaces/  msg・srv・action（ノード同士の約束の型）
    palpation_perception/  D405 ＋ YOLO で腫瘍を見つけて形を測る（/find_tumor・/precise_measure）
    palpation_planner/     形からつまみ方を計算する（/plan_grasp、強化学習の方策を含む）
    hand_driver/           ハンドのサーボを動かす（/hand/…、C++）
    palpation_description/ xArm7 ＋ ハンド ＋ D405 の URDF、カメラとハンドの付き方
    palpation_bringup/     上のノードをまとめて起動する launch
    palpation_task/        司令塔：探す → 測る → 計算 → 構える → つまむ の順に呼ぶ
```

## 環境を作る（初回だけ）
1. WSL の Ubuntu に Docker Engine を入れる（Docker Desktop ではなく）
   https://docs.docker.com/engine/install/ubuntu/
2. ハンドの USB を WSL に渡す（Windows の PowerShell、管理者）。D405 は渡さない（下の「カメラ」）
   `winget install usbipd` → `usbipd list` → `usbipd bind --busid <ID>` → `usbipd attach --wsl --busid <ID>`
3. WSL で
   ```
   cd /mnt/c/Users/takan/Desktop/岩田研/卒論/統合_ROS/docker
   docker compose build           # 初回と Dockerfile を変えたとき
   docker compose up -d           # コンテナを起動（終わるときは docker compose down）
   docker compose exec ros bash   # ターミナルを増やすときもこれ
   ```
4. コンテナの中で `cd /ws && colcon build --symlink-install && source install/setup.bash`

## 動かす（アームなし）
```
ros2 launch palpation_bringup bringup.launch.py        # カメラ・計算・ハンド・rviz
ros2 run palpation_task task_node                      # 別のターミナルで。Enter で進む
```
bringup.launch.py の引数：`driver:=tcp|official`（カメラ、既定 tcp）、`hand:=false`（ハンドなし）、`rviz:=false`、`teleop:=true`（rviz のスライダーで実機の関節を動かす）

## カメラ（D405）
WSL ＋ usbipd では D405 の画像が途中で切れて使えない。
そのため WSL では D405 を Windows で読み、TCP でコンテナに送る。どちらでも同じトピック名で出るので、後ろのノードは同じ。

| 環境 | Windows 側 | コンテナ側 |
|---|---|---|
| WSL | `pip install pyrealsense2 numpy`（1回）→ `python windows\rs_sender.py`（止めるのは Ctrl+C） | `driver:=tcp` |
| ネイティブ Ubuntu | なし | `driver:=official` |

rs_sender.py は既定 1280x720 15fps、送り先 127.0.0.1:5005（WSL が localhost を中に転送する）。

## 計測の記録
画像・数値・プロファイルの図は `ws/logs/`（Windows からも見える）。

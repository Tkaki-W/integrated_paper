[English](README.md) | 日本語

# 自動触診ロボット（ROS 2 版）

手首のカメラで皮膚ファントム（腫瘍の模型を埋めたゲルの皮膚）の腫瘍を見つけ、形を測り、ロボットハンドでつまむシステム。先行研究の触診 AI が動作できるように、触覚センサの全面が腫瘍に触れた状態でつまむことを目指す。

つまみ方は、幾何の式の答えを、シミュレーション（MuJoCo）で学習した強化学習の方策で補正して決める。アームの動きは MoveIt 2 で計画し、机にぶつからない手首の向きを選んで近づく。

システムは ROS 2（Jazzy）で作成した。早稲田大学 岩田研究室での卒業論文の研究。



https://github.com/user-attachments/assets/e715f31f-ee81-48ef-b75b-f736a3393e96



**ハードウェア**
- アーム：UFACTORY xArm7
- ハンド：研究室で作った触診用ハンド（シリアルサーボ16個）。視触覚センサを載せた指と、振動子を載せた指の2本でつまむ
- カメラ：Intel RealSense D405（手首に固定）

## 動きの流れ
<img src="docs/flow_ja.png" width="860" alt="診察開始 → 位置・姿勢の計測 → 位置調節 → 形状の計測 → つまむ構え → つまむ → 触診AI">

このリポジトリに入っているのは ②〜⑥。⑦ の触診 AI は先行研究のもので、ここには含まない。

図に描いていない動き：
- ③ では、指が腫瘍の短軸に沿うように手首も回す
- ④ で皮膚が傾いていたら、ハンドを皮膚に正対させてから測り直す
- ⑥ では、腫瘍の上から皮膚に垂直にまっすぐ下りてつまみ、保持してから離して上がる

アームの動きはすべて MoveIt 2 で計画する。机との衝突を調べ、関節が急に回る経路は使わない。

## シミュレーションで学習したつまみ方の補正
<img src="https://raw.githubusercontent.com/Tkaki-W/mujoco_residual/master/results/m1_oblique_closed.png" width="360" alt="MuJoCo で、視触覚センサの指と振動子の指が腫瘍をつまむところ">

視触覚センサは、柔らかいゲルの面で腫瘍に触れる。このゲルの中心を腫瘍に当てたい。まず、腫瘍を球とみなした幾何の式でつまみ方を決める。測った高さ *R* と半径 *r* から、各指のスライド量とロール角、ハンドを置く位置が決まる。丸い腫瘍ならほとんどうまくいくが、細長い（楕円体の）腫瘍ではゲルの片側の縁しか当たらない。

<img src="docs/rl_robot.png" width="680" alt="実機では、球の式の答えに Actor の補正を足す">

そこで方策には、式の答えに足す小さな補正（**残差**）だけを学習させた。補正するのは、ハンドの位置（3方向）と各指のロール角。方策に入れるのは、実機のカメラで測るのと同じ、腫瘍の断面の高さ。ハンドの CAD の形と、実物の D405 に合わせたノイズを使い、MuJoCo の中で PPO で学習した。

| シミュレーション | 式だけ | 式＋方策 |
|---|---|---|
| ランダムな楕円体（150個） | 43% | 99% |
| ランダムな球（150個） | 92% | 96% |
| 評価用で一番細長い腫瘍（2.5:1、50回） | 0% | 98% |
| 評価用で一番深い腫瘍（直径25 mm の球、75% 埋没、50回） | 16% | 100% |

評価用の8種類の腫瘍では、どれも成功率が 96〜100% だった。

これはシミュレーションの結果。実機を式だけで動かすときは `ros2 run palpation_task task_node --ros-args -p rl:=false`。

式・学習の設定・結果の詳細：[mujoco_residual](https://github.com/Tkaki-W/mujoco_residual)

## システムの設計

### ノード
<img src="docs/node_graph.png" width="860" alt="palpation_task が計測・計算・ハンド・MoveIt のノードを呼ぶ。関節の角度は tf になる">

`palpation_task` が、上の手順を順番に呼び出す。各手順は ROS 2 のサービスかアクションなので、1つだけ試したり、入れ替えたりできる。

### 座標系（tf2）
ロボット全体を1つの tf の木で表し、カメラで見た腫瘍の位置をアームの座標に変換する。カメラとハンドの取り付け位置は実測で校正した（ChArUco ボードを使ったハンドアイ校正で、ばらつきは平均 2.0 mm）。

### 手首の向きの選び方
腫瘍を短軸ではさむ手首の向きは、θ と θ + 180° の2つある。
机の近くや曲がった面では、片方しか使えないことが多い。そこで両方について、ぶつからずに手首を回す経路と、腫瘍の上に届く関節角（IK）があるかを MoveIt に聞く。両方使えるときは、関節の回る量が少ない方を選ぶ。

<img src="docs/rviz.png" width="600" alt="RViz に表示した、ハンド付き xArm7 の MoveIt 2 のモデルと机">

MoveIt 2 に載せたロボットのモデルと、衝突を調べる机（RViz）。青が視触覚センサの指、橙が振動子の指。

## パッケージ（`ws/src/`）
| パッケージ | 役割 |
|---|---|
| `palpation_interfaces` | ノードどうしで使う msg・srv・action の型 |
| `palpation_perception` | 腫瘍の検出と形の計測（YOLOv8＋深度、重みは `models/`）。カメラは TCP か公式の RealSense ノード |
| `palpation_planner` | 測った形からつまみ方を計算する（幾何の式＋MuJoCo で学習した残差方策。`use_policy` で切り替え、既定はあり） |
| `hand_driver` | ハンドのサーボを動かす C++（rclcpp）のドライバ。サービス、つまむアクション、`joint_states` |
| `palpation_description` | xArm7・ハンド・D405 の URDF と、取り付けの値（`extrinsics.yaml`） |
| `palpation_moveit_config` | ハンドとカメラを付けたアームの MoveIt 2 の設定 |
| `palpation_bringup` | 全部をまとめて起動する launch。`arm:=`・`hand:=` でアームとハンドの有無を切り替える |
| `palpation_task` | 手順を順番に進めるノード |

## 準備
Windows 11 ＋ WSL2（Ubuntu 24.04）の Docker Engine で開発した。ネイティブの Ubuntu では未確認。全部を1つの Docker コンテナで動かし、YOLO は CPU で動く。

1. WSL の Ubuntu に [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) を入れる（Docker Desktop ではなく）
2. ハンドの USB シリアルを usbipd で WSL に渡す（管理者の PowerShell）：
   `usbipd bind --busid <ID>` → `usbipd attach --wsl --busid <ID>`
   （ポートは `hand_driver/config/hand_driver.yaml` に書く。`/dev/serial/by-id/` の名前を使う）
3. コンテナを作って起動する
   ```
   cd docker
   docker compose build
   docker compose up -d
   docker compose exec ros bash      # ターミナルを増やすときもこれ
   ```
4. コンテナの中で `cd /ws && colcon build --symlink-install && source install/setup.bash`
5. カメラの取り付けを校正する（最初に1回と、カメラを付け直したとき）：
   `ws/tools/charuco_7x5_20mm_A4.pdf` を倍率 100% で印刷し、平らで硬い板に貼って机に置く。MoveIt とカメラを起動し（`bringup.launch.py arm:=true robot_ip:=<xArm の IP>`）、カメラをボードの 15〜20 cm 上に置いてから
   ```
   python3 /ws/tools/hand_eye_calib.py --auto
   ```
   アームがボードのまわりで、傾けたりひねったりした姿勢を順にとる（動く前に毎回 Enter）。最後に `y` で `extrinsics.yaml` に書き込む。元のファイルは `.bak` に残る
6. ハンドの取り付けを校正する（5 のあとと、ハンドを付け直したとき）：ファントムを水平に置き、アームとハンドありで launch を起動し直してから
   ```
   python3 /ws/tools/calib_hand.py           # キーでゲルの中心を腫瘍のてっぺんに合わせて Enter
   python3 /ws/tools/calib_hand.py --check   # 確認：ゲルの中心を、てっぺんの 5 mm 上へ動かす
   ```
   校正のたびに launch を起動し直すと、新しい値が読み込まれる

**WSL でのカメラ**：usbipd 経由だと D405 の画像が途中で切れる。そのため WSL では、Windows 側の `windows/rs_sender.py` でカメラを読み（`pip install pyrealsense2 numpy` のあと `python windows\rs_sender.py`。1280x720・15 fps、送り先 127.0.0.1:5005）、TCP でコンテナに送る（`driver:=tcp`、`bringup.launch.py` の既定）。ネイティブの Ubuntu では公式の RealSense ノードを使う（`driver:=official`）。どちらも同じトピックを出す。

**ハンドがつながらないとき**：ハンドの電源 → USB を渡す（`usbipd attach --wsl --busid <ID>`）→ launch、の順に行う。ハンドの電源を入れ直すと、USB が切れてサーボの力も抜けるので、もう一度 USB を渡して launch を起動し直す。`--auto-attach` を使うと WSL には自動で戻るが、コンテナから見えないことがある。そのときはコンテナを再起動する。

## 動かす
ターミナルを2つ使う。`palpation_task` は途中で Enter を待つので、別に起動する。
```
ros2 launch palpation_bringup bringup.launch.py arm:=true robot_ip:=<xArm の IP>   # カメラ・計測・計算・ハンド・アーム・MoveIt・rviz
ros2 run palpation_task task_node
```
始める前に、カメラがファントムを 15〜20 cm 上から見下ろす位置にアームを動かしておく（xArm の Web 画面など）。そこから腫瘍の真上 120 mm までは自動で動く。大きな動きは、先に rviz に表示され、Enter を押すと動く（`s` ＋ Enter で中止）。**カメラを真上に合わせ直す小さな動きと、最後に上がる動きは、確認なしで動く。** アームは関節の速さを最大の 10% に制限しているが、xArm の非常停止は手元に置いておくこと。

`bringup.launch.py` の引数：

| 引数 | 既定 | 意味 |
|---|---|---|
| `arm` | `false` | アームのドライバと MoveIt を起動する。`robot_ip` がなければ、にせ物のアーム |
| `robot_ip` | （空） | xArm の IP アドレス |
| `hand` | `true` | 実機のハンドにつなぐ（起動するとすぐ指が動く） |
| `driver` | `tcp` | カメラの入力：`tcp`（WSL）か `official`（ネイティブ Ubuntu） |
| `rviz` | `true` | rviz を出す |
| `teleop` | `false` | スライダーで実機のハンドの関節を動かす（アームなしのときだけ） |
| `octomap` | `false` | アームありのとき、カメラの点群も障害物にする |

`task_node` は、MoveIt が動いていればアームを使う。アームなしのときは、アームの動きを飛ばし、ファントムを指の間に持ってくるように聞く（`--ros-args -p arm:=false` で強制できる）。

## フォルダ
```
docker/     Dockerfile と compose.yaml
docs/       図（1_〜6_ は、アームをつなぐ前の古いシステム図）
windows/    rs_sender.py（WSL のときのカメラ）
ws/src/     ROS 2 のパッケージ
ws/tools/   hand_eye_calib.py（カメラの校正）と calib_hand.py（ハンドの校正）
```

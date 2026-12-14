# palpation_planner（構えの計算ノード）

`統合/steps/plan.py` の前半（形 → 球の式 → 強化学習の補正 → ハンドの置き方）をサービスにしたもの。
アームの目標位置（plan.py の後半）は、司令塔が tf で出す。

| 元 | ここ |
|---|---|
| steps/plan.py の plan()・correction() | palpation_planner/core.py（ROS なし）|
| ― | palpation_planner/planner_node.py（サービス `plan_grasp`）|
| hand_sim/（Mojuco のコピー） | hand_sim/（そのまま。名前を変えると方策が読めない）|
| models/run11.zip | models/run11.zip |

## 確かめる（実機なし）
```
cd /ws && colcon build --symlink-install && source install/setup.bash
cd /ws/src/palpation_planner && python3 -m pytest test -q      # 前の plan.json と同じ答えが出るか（3 件）
ros2 run palpation_planner planner_node                          # 別のターミナルで ↓
ros2 service call /plan_grasp palpation_interfaces/srv/PlanGrasp "{profile_u: [...], profile_v: [...], use_policy: true}"
```

# hand_sim（Mujoco からのコピー）

構えを決める計算です。シミュレーション（Mujoco）と実機で同じものを使います。MuJoCo は要りません。

| ファイル | 中身 |
|---|---|
| observation.py | プロファイル → R・r（estimate）、強化学習の観測（actor_obs）、補正の大きさ（ACT_SCALE） |
| baseline.py | 球の式（sphere_formula）・1本で押す式（press_formula）・ハンドの置き方（placement） |
| circle_fit.py | 円フィット |
| config.py | ハンドの寸法（ゲルの厚み gel_t など） |
| policy.py | 方策のネットワークの形。方策の zip を読むときに要る（無いと PPO.load でエラー） |

## どの時点のコピーか

- Mujoco（GitHub: mujoco_residual）のコミット `50be39e`
- 方策 `models/run11.zip`（Mujoco の results/run11/final.zip）と組

## 方策を入れ替えるとき

方策と、この計算（ACT_SCALE・gel_t・観測の作り方）は組になっています。
新しい run を使うときは、**その run を学習したときの Mujoco から、このフォルダの .py もまとめてコピーし直してください**。

1. Mujoco/results/<run>/final.zip → palpation_planner/models/<run>.zip
2. Mujoco/hand_sim/ の `__init__.py`・observation.py・baseline.py・circle_fit.py・config.py・policy.py → palpation_planner/hand_sim/
3. planner_node のパラメータ `policy_2fingers`（既定は models/run11.zip）を新しい zip に
4. この README の「どの時点のコピーか」を書き直す

# palpation_description

xArm7 ＋ 触診ハンド ＋ D405 のロボットモデル（URDF/xacro）。tf の木の形はここで決まる。

```
world → link_base → link1 … link7 → link_eef（フランジ）
                                       ├─ hand_base（ハンドの CAD 座標）
                                       │    ├─ gel_slider → gel_base → gel_link1 → gel_link2 → gel_center
                                       │    ├─ pad_slider → pad_base → pad_link1 → pad_link2 → pad_center
                                       │    ├─ f1_root_link → f1_j3_link → f1_j2_link → f1_j1_link（①外側の指、x＋側）
                                       │    └─ f4_root_link → f4_j3_link → f4_j2_link → f4_j1_link（④外側の指、x−側）
                                       └─ camera_link（ここから先は realsense2_camera が出す）
```

## 見る（実機なし）
```bash
cd /ws && colcon build --symlink-install --packages-select palpation_description
source install/setup.bash
ros2 launch palpation_description display.launch.py
```
スライダーの窓で関節を動かせる。gel_center / pad_center はゲル面・パッド面の中心（z 軸＝面の外向き）。

## 付き方の数値：config/extrinsics.yaml
- hand_mount（フランジ → ハンド）：治具の STEP と上の板の実測（厚み10、後ろへ45、左右0）から
- camera_mount（フランジ → camera_link）：向きは calib.json の R_tool_camera、位置は治具の D405 の付け位置から（基準点は推定）
- ハンドアイ校正でこのファイルを上書きする。別のファイルを使うときは `extrinsics:=/path/to.yaml`

## 関節の決まり（hand_driver の /hand/joint_states と同じ）
| 関節 | 単位 | ＋の向き |
|---|---|---|
| gel_slide, pad_slide | m | CAD の位置から外側（実機の内側の限界が 0.005） |
| gel_roll, pad_roll | rad | 内側に傾ける（0 で面が真下） |
| gel_flex, pad_flex | rad | 下に曲げる |
| gel_flex2, pad_flex2 | rad | 下に曲げる |
| f1_root, f4_root（付け根） | rad | 下に曲げる |
| f1_j3, f4_j3（第三） | rad | 内側に曲げる |
| f1_j2・j1, f4_j2・j1（第二・第一） | rad | 下に曲げる |

①④の付け根の軸の位置は CAD の軸受けから推定したもの。実機とずれていたら hand.xacro の aux_finger を直す。

メッシュは Mujoco/assets/meshes のコピー（palm_palm_1 は手のひら palm_palm_1_body と①④の指 f*_link0〜3 に切り分けた）と、治具の下のパーツ（jig_lower.stl、STEP から変換）。上の板は箱＋円で近似。（palm_palm_0 は CAD に混じっていた細い棒を消した）。

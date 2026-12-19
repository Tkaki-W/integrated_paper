# ゲル中心の位置を実測して、extrinsics.yaml の hand_mount（手先 → ハンド）を直す（統合の calib_hand.py の ROS 版）
#
#   python3 /ws/tools/calib_hand.py           測る → y で hand_mount の xyz を書きかえる
#   python3 /ws/tools/calib_hand.py --check   今の hand_mount で、ゲル中心をてっぺんの 5mm 上へ持っていく（確かめ用）
#
# 前提: bringup を arm:=true で起動済み。ファントムは傾けずに置く。ハンドは構え slide 5・roll 0（このスクリプトがする）
#
# 測り方
#   1. いつもの手順（探す → カメラを真上 120mm → 測る）で、腫瘍のてっぺんの位置を link_base で出す
#   2. 今のモデルで、ゲル中心をてっぺんの 10mm 上へ持っていく
#   3. キーでアームを少しずつ動かし、ゲル中心をてっぺんに合わせる（横から見て、紙 1 枚ぶん上。押し付けない）→ Enter
#   4. 「その手先から見たてっぺん」＝ 本物のゲル中心。モデルの gel_center との差だけ hand_mount の xyz をずらす
#      （向き rpy は変えない。位置の差は手先の座標で出るので、hand_mount の xyz にそのまま足せる）
import json
import os
import re
import sys
import termios
import time
import tty

import numpy as np
import rclpy

from palpation_task.task_node import BASE, EEF, Task

EXTRINSICS = "/ws/src/palpation_description/config/extrinsics.yaml"
LOG_DIR = "/ws/logs"
START_GAP = 0.010       # 合わせ始める高さ：てっぺんの 10mm 上
CHECK_GAP = 0.005       # --check で止める高さ
STEPS = {"1": 0.0005, "2": 0.001, "3": 0.005, "4": 0.020}
KEYS = {"a": (-1, 0, 0), "d": (1, 0, 0), "s": (0, -1, 0), "w": (0, 1, 0), "f": (0, 0, -1), "r": (0, 0, 1)}
HELP = """
キーでアームを動かす（link_base の向きで。1 回ごとに動く）
  a / d : x − / x +      s / w : y − / y +      f / r : z − （下）/ z + （上）
  1 / 2 / 3 / 4 : 1 回の移動量 0.5 / 1 / 5 / 20 mm
  Enter : この位置を記録     q : やめる
"""


def getch():
    # Enter を待たずに 1 文字読む
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def measure_top(node):
    # 探す → カメラを真上へ → 測る。てっぺん（link_base）と皮膚の法線を返す
    d = node.approach()
    if d is None:
        return None, None
    m, center, normal = node.measure(d.header.frame_id)
    if m is None:
        return None, None
    top = node.point_in_base(m.top.header.frame_id, m.top.point)
    tilt = np.degrees(np.arccos(np.clip(normal[2], -1, 1)))
    print(f"てっぺん ({top[0] * 1000:.1f}, {top[1] * 1000:.1f}, {top[2] * 1000:.1f}) mm、皮膚の傾き {tilt:.1f}°")
    if tilt > 5:
        print("※ ファントムが傾いています。水平に置いたほうが正確です")
    return top, normal


def gel_to(node, point, label):
    # 今の向きのまま、モデルのゲル中心を point に持っていく（上げる → 横 → 下ろす）
    E = node.mat(BASE, EEF)
    gel = node.mat(EEF, "gel_center")[:3, 3]
    G = E.copy()
    G[:3, 3] = point - E[:3, :3] @ gel
    up = max(E[2, 3], G[2, 3]) + 0.040
    a, b = E.copy(), G.copy()
    a[2, 3] = b[2, 3] = up
    return node.move([a, b, G], label)


def jog(node):
    step = STEPS["2"]
    print(HELP + f"移動量 {step * 1000} mm")
    while True:
        k = getch().lower()
        if k == "q":
            return None
        if k in ("\n", "\r"):
            return node.mat(BASE, EEF)
        if k in STEPS:
            step = STEPS[k]
            print(f"移動量 {step * 1000} mm")
        elif k in KEYS:
            M = node.mat(BASE, EEF)
            M[:3, 3] += np.array(KEYS[k]) * step
            node.move([M], "ずらす", confirm=False)
            g = (node.mat(BASE, "gel_center"))[:3, 3] * 1000
            print(f"モデルのゲル中心 ({g[0]:.1f}, {g[1]:.1f}, {g[2]:.1f}) mm")


def write_hand_mount(xyz, note):
    with open(EXTRINSICS, encoding="utf-8") as f:
        s = f.read()
    m = re.search(r"hand_mount:\n  xyz: \[(.*?)\]", s)
    if m is None:
        print("extrinsics.yaml の hand_mount が見つかりません。手で書いてください")
        return
    old = m.group(1)
    new = f"hand_mount:\n  xyz: [{xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}]"
    s = s[:m.start()] + f"#   → {time.strftime('%Y-%m-%d %H:%M')} calib_hand.py で実測（{note}、前: [{old}]）\n" + new + s[m.end():]
    with open(EXTRINSICS, "w", encoding="utf-8") as f:
        f.write(s)
    print(f"書きました: {EXTRINSICS}（元に戻すなら git checkout）。bringup を起動し直すと反映されます")


def read_hand_mount():
    with open(EXTRINSICS, encoding="utf-8") as f:
        m = re.search(r"hand_mount:\n  xyz: \[(.*?)\]", f.read())
    return np.array([float(v) for v in m.group(1).split(",")])


def calibrate(node):
    top, normal = measure_top(node)
    if top is None:
        return
    input(f"ゲル中心をてっぺんの {START_GAP * 1000:.0f}mm 上へ動かします（今のモデルで）。Enter")
    if not gel_to(node, top + START_GAP * normal, "ゲル中心をてっぺんの上へ"):
        return
    print("\nゲル中心をてっぺんに合わせて Enter（横から見て、紙 1 枚ぶん上。押し付けない）")
    E = jog(node)
    if E is None:
        print("やめました（書いていません）")
        return
    real = (np.linalg.inv(E) @ np.append(top, 1.0))[:3]      # 本物のゲル中心（手先の座標）
    model = node.mat(EEF, "gel_center")[:3, 3]                 # モデルのゲル中心（手先の座標）
    delta = real - model
    hb = node.mat(BASE, "hand_base")[:3, :3].T @ (E[:3, :3] @ delta)   # 同じ差をハンドの座標で（読みやすさ用）
    print(f"\nモデル → 本物のずれ  {np.linalg.norm(delta) * 1000:.1f} mm"
          f"（ハンドの座標で ゲル指側 {hb[0] * 1000:+.1f}、指先側 {-hb[1] * 1000:+.1f}、上 {hb[2] * 1000:+.1f} mm）")
    os.makedirs(LOG_DIR, exist_ok=True)
    log = os.path.join(LOG_DIR, time.strftime("calib_hand_%Y%m%d_%H%M%S.json"))
    with open(log, "w") as f:
        json.dump({"top_base": top.tolist(), "eef_at_touch": E.tolist(),
                   "gel_real_eef": real.tolist(), "gel_model_eef": model.tolist()}, f, indent=2)
    print(f"記録: {log}")
    new = read_hand_mount() + delta
    print(f"hand_mount xyz → [{new[0]:.4f}, {new[1]:.4f}, {new[2]:.4f}]")
    if input("extrinsics.yaml に書きますか？ y で書く > ").strip().lower() == "y":
        write_hand_mount(new, f"ずれ {np.linalg.norm(delta) * 1000:.1f}mm")
    up = node.mat(BASE, EEF)
    up[2, 3] += 0.040
    node.move([up], "上げる", confirm=False)


def check(node):
    top, normal = measure_top(node)
    if top is None:
        return
    if gel_to(node, top + CHECK_GAP * normal, f"ゲル中心をてっぺんの {CHECK_GAP * 1000:.0f}mm 上へ"):
        print("着きました。ゲル中心がてっぺんの真上・約 5mm 上にあるか、横から見て確かめてください")
        input("Enter で上げる")
        up = node.mat(BASE, EEF)
        up[2, 3] += 0.040
        node.move([up], "上げる", confirm=False)


def main():
    rclpy.init()
    node = Task()
    try:
        if not node.arm:
            print("MoveIt が見つかりません。bringup を arm:=true で起動してください")
            return
        input("カメラがファントムを 15〜20cm 上から見下ろす位置にアームを置き、ファントムは水平にして Enter")
        node.stance(5, 5, 0)
        time.sleep(1.0)
        if "--check" in sys.argv:
            check(node)
        else:
            calibrate(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

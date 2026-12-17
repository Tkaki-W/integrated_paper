#!/usr/bin/env python3
"""ハンドアイ校正（カメラが手先に付いている：eye-in-hand）
  机に ChArUco ボード（7x5、DICT_4X4_50。既定はマス20mm・マーカー15mm ＝ charuco_7x5_20mm_A4.pdf を等倍で印刷）を置く。
  記録するもの: 手先の位置（tf: link_base → link_eef）と、カメラから見たボードの位置（画像から）
  出すもの: link_eef → camera_link（extrinsics.yaml の camera_mount）。最後に y で extrinsics.yaml に書き込む

  使い方（T2 の MoveIt と、T1 のカメラを起動しておく）
    python3 /ws/tools/hand_eye_calib.py --auto     おすすめ。カメラをボードの 15〜20cm 真上に置いて Enter →
                                                   ボードの中心を見たまま、傾けた・ひねった姿勢を自動で回って記録する
    python3 /ws/tools/hand_eye_calib.py            手で姿勢を変えて Enter（記録）。終わったら q + Enter
    --square 0.010 --marker 0.0075                 前のボード（マス10mm）を使うとき

  回転の校正には「いろいろな向き」が要る。同じ向きのまま平行移動した組は、回転の情報にならない。
  --auto は前後・左右に ±15°・±25°、光軸まわりに ±30° などの姿勢を回る（各移動の前に Enter で確認）
"""
import argparse
import math
import os
import re
import shutil
import threading
import time

import cv2
import numpy as np
import rclpy
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.srv import GetCartesianPath
from geometry_msgs.msg import Pose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

NS = "/camera/camera"
BASE, EEF, OPT = "link_base", "link_eef", "camera_color_optical_frame"
Q_LINK_OPT = (-0.5, 0.5, -0.5, 0.5)     # camera_link → 光学フレーム（rs_tcp_node・公式ドライバと同じ）
EXTRINSICS = "/ws/src/palpation_description/config/extrinsics.yaml"
JUMP_RAD = 0.35                          # 経路の途中で関節がこれ以上飛ぶなら動かさない
# --auto で回る姿勢：光学フレームの (x まわり, y まわり, 光軸 z まわり) [度]。ボードの中心を中心に回す
AUTO_POSES = [(15, 0, 0), (-15, 0, 0), (0, 15, 0), (0, -15, 0),
              (25, 0, 0), (-25, 0, 0), (0, 25, 0), (0, -25, 0),
              (15, 15, 0), (-15, -15, 0), (15, -15, 0), (-15, 15, 0),
              (0, 0, 30), (0, 0, -30), (20, 0, 30), (0, 20, -30), (-20, 0, -30), (0, -20, 30)]


def q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def m2q(R):
    t = np.trace(R)
    if t > 0:
        s = 2 * math.sqrt(t + 1)
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2 * math.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
    q = [0.0, 0.0, 0.0, 0.0]
    q[i], q[j], q[k], q[3] = s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s, (R[k, j] - R[j, k]) / s
    return tuple(q)


def m2rpy(R):
    # 回転行列 → URDF の rpy（x→y→z の順に回す）
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    return math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])


def rot_xyz(ax, ay, az):
    ax, ay, az = (math.radians(v) for v in (ax, ay, az))
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def T(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, np.ravel(t)
    return M


def wait(fut, timeout=60.0):
    # 別のスレッドで spin しているので、ここでは終わるのを待つだけ
    end = time.time() + timeout
    while not fut.done():
        if time.time() > end:
            raise TimeoutError("返事が来ません")
        time.sleep(0.01)
    return fut.result()


class Calib(Node):
    def __init__(self, square, marker):
        super().__init__("hand_eye_calib")
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.img, self.img_t, self.K, self.D = None, 0.0, None, None
        self.create_subscription(Image, NS + "/color/image_rect_raw", self.on_img, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, NS + "/color/camera_info", self.on_info, qos_profile_sensor_data)
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.square = square
        self.board = cv2.aruco.CharucoBoard((7, 5), square, marker, d)
        self.det = cv2.aruco.CharucoDetector(self.board)
        self.samples = []   # (T_base_eef, T_cam_board)
        self.cli_cart = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.act_exec = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")

    def on_img(self, m):
        self.img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        self.img_t = time.time()

    def on_info(self, m):
        self.K, self.D = np.array(m.k).reshape(3, 3), np.array(m.d)

    def mat(self, target, source):
        t = self.tf.lookup_transform(target, source, Time()).transform
        return T(q2m((t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w)),
                 (t.translation.x, t.translation.y, t.translation.z))

    def board_pose(self):
        gray = cv2.cvtColor(self.img, cv2.COLOR_RGB2GRAY)
        cc, ci, _, _ = self.det.detectBoard(gray)
        if ci is None or len(ci) < 8:
            return None, 0
        obj, imgp = self.board.matchImagePoints(cc, ci)
        ok, rvec, tvec = cv2.solvePnP(obj, imgp, self.K, self.D)
        if not ok:
            return None, len(ci)
        return T(cv2.Rodrigues(rvec)[0], tvec), len(ci)

    def record(self):
        if self.img is None or self.K is None:
            print("  カメラの画像がまだ来ていません")
            return None
        Tcb, n = self.board_pose()
        if Tcb is None:
            print(f"  ボードが見つかりません（コーナー {n} 個）。ボード全体が映るようにしてください")
            return None
        try:
            Tbe = self.mat(BASE, EEF)
        except Exception as e:
            print(f"  アームの位置が取れません（MoveIt かアームのドライバは動いていますか？）: {e}")
            return None
        self.samples.append((Tbe, Tcb))
        print(f"  {len(self.samples)} 個目を記録（コーナー {n} 個、ボードまで {np.linalg.norm(Tcb[:3, 3]) * 1000:.0f} mm）")
        return Tcb

    # ---------- --auto：MoveIt で直線に動かす ----------
    def move_to(self, M):
        req = GetCartesianPath.Request()
        req.header.frame_id = BASE
        req.start_state.is_diff = True
        req.group_name = "arm"
        req.link_name = EEF
        p = Pose()
        p.position.x, p.position.y, p.position.z = (float(v) for v in M[:3, 3])
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in m2q(M[:3, :3]))
        req.waypoints = [p]
        req.max_step = 0.005
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = 0.1
        req.max_acceleration_scaling_factor = 0.1
        res = wait(self.cli_cart.call_async(req))
        q = np.array([pt.positions for pt in res.solution.joint_trajectory.points])
        jump = float(np.abs(np.diff(q, axis=0)).max()) if len(q) > 1 else 0.0
        if res.fraction < 0.999:
            print(f"  経路が {res.fraction * 100:.0f}% までしか作れません（届かない・ぶつかる）。とばします")
            return False
        if jump > JUMP_RAD:
            print(f"  途中で関節が {math.degrees(jump):.0f}° 飛ぶ経路です。とばします")
            return False
        a = input("  rviz で確認して Enter で動かす（s + Enter でとばす、q + Enter で終わる）> ").strip()
        if a in ("s", "q"):
            return a
        gh = wait(self.act_exec.send_goal_async(ExecuteTrajectory.Goal(trajectory=res.solution)))
        r = wait(gh.get_result_async(), timeout=120.0).result
        if r.error_code.val != 1:
            print(f"  実行に失敗しました（{r.error_code.val}）")
            return False
        return True

    def auto(self):
        print("MoveIt を待っています…")
        self.cli_cart.wait_for_service()
        self.act_exec.wait_for_server()
        input("カメラがボードの 15〜20cm 真上からボード全体を見ている位置にアームを置いたら Enter")
        Tcb = self.record()
        if Tcb is None:
            return
        # ボードの中心（台座から見た位置）と、そのときの手先・光学フレームの向き
        E0 = self.samples[0][0]
        O0 = self.mat(BASE, OPT)
        c = Tcb @ np.array([7 * self.square / 2, 5 * self.square / 2, 0.0, 1.0])
        center = (self.mat(BASE, OPT) @ c)[:3]
        for i, (ax, ay, az) in enumerate(AUTO_POSES):
            Rd = O0[:3, :3] @ rot_xyz(ax, ay, az) @ O0[:3, :3].T      # 光学フレームの軸まわりの回転（台座の座標で）
            M = T(Rd @ E0[:3, :3], center + Rd @ (E0[:3, 3] - center))  # ボードの中心を中心に回した手先
            print(f"\n[{i + 1}/{len(AUTO_POSES)}] 前後 {ax:+d}°・左右 {ay:+d}°・ひねり {az:+d}°")
            r = self.move_to(M)
            if r == "q":
                break
            if r is True:
                time.sleep(1.0)                                     # 止まって、新しい画像が来るのを待つ
                self.record()
        print("\n最初の位置に戻ります")
        self.move_to(E0)

    def solve(self):
        if len(self.samples) < 5:
            print("5 個以上記録してください")
            return
        Rg = [s[0][:3, :3] for s in self.samples]
        tg = [s[0][:3, 3] for s in self.samples]
        Rc = [s[1][:3, :3] for s in self.samples]
        tc = [s[1][:3, 3] for s in self.samples]
        best = None
        for name, meth in (("Tsai", cv2.CALIB_HAND_EYE_TSAI), ("Park", cv2.CALIB_HAND_EYE_PARK)):
            R, t = cv2.calibrateHandEye(Rg, tg, Rc, tc, method=meth)
            Teo = T(R, t)                                              # link_eef → 光学フレーム
            Tel = Teo @ np.linalg.inv(T(q2m(Q_LINK_OPT), (0, 0, 0)))   # link_eef → camera_link
            # 確かめ：どの姿勢から見ても、ボードは台座から見て同じ場所にあるはず → ばらつき [mm]
            pts = np.array([(s[0] @ Teo @ s[1])[:3, 3] for s in self.samples]) * 1000
            spread = np.linalg.norm(pts - pts.mean(axis=0), axis=1)
            r, p, y = m2rpy(Tel[:3, :3])
            print(f"\n[{name}] ボードの位置のばらつき：平均 {spread.mean():.1f} mm、最大 {spread.max():.1f} mm")
            print(f"  xyz: [{Tel[0, 3]:.4f}, {Tel[1, 3]:.4f}, {Tel[2, 3]:.4f}]")
            print(f"  rpy: [{r:.6f}, {p:.6f}, {y:.6f}]")
            if best is None or spread.mean() < best[0]:
                best = (spread.mean(), name, Tel[:3, 3], (r, p, y))
        os.makedirs("/ws/logs", exist_ok=True)
        np.save("/ws/logs/handeye_samples_" + time.strftime("%Y%m%d_%H%M%S") + ".npy",
                np.array([np.stack(s) for s in self.samples]))
        print("\n記録は /ws/logs/handeye_samples_*.npy に保存しました")
        if input(f"\nばらつきの小さい {best[1]} の値を extrinsics.yaml の camera_mount に書きますか？ (y/N) > ").strip() == "y":
            write_camera_mount(best[2], best[3], best[0], best[1], len(self.samples))


def write_camera_mount(xyz, rpy, spread, name, n):
    # extrinsics.yaml の camera_mount の xyz・rpy だけを書きかえる（元は .bak に残す）
    with open(EXTRINSICS, encoding="utf-8") as f:
        s = f.read()
    new = (f"camera_mount:\n  xyz: [{xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}]\n"
           f"  rpy: [{rpy[0]:.6f}, {rpy[1]:.6f}, {rpy[2]:.6f}]")
    s2, k = re.subn(r"camera_mount:\n  xyz: \[.*?\]\n  rpy: \[.*?\]", new, s)
    if k != 1:
        print("extrinsics.yaml の camera_mount が見つかりません。手で書いてください")
        return
    s2 = s2.replace(new, f"#   → {time.strftime('%Y-%m-%d %H:%M')} hand_eye_calib.py（{name}、{n} 組、ばらつき平均 {spread:.1f}mm）\n" + new)
    bak = EXTRINSICS + time.strftime(".%Y%m%d_%H%M%S.bak")
    shutil.copy(EXTRINSICS, bak)
    with open(EXTRINSICS, "w", encoding="utf-8") as f:
        f.write(s2)
    print(f"書きました: {EXTRINSICS}（元は {bak}）。palpation_description をビルドして、T1・T2 を起動し直すと反映されます")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true", help="姿勢を自動で回る（MoveIt を使う）")
    ap.add_argument("--square", type=float, default=0.020, help="ボードのマスの大きさ [m]")
    ap.add_argument("--marker", type=float, default=0.015, help="ボードのマーカーの大きさ [m]")
    a = ap.parse_args()
    rclpy.init()
    node = Calib(a.square, a.marker)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    if a.auto:
        node.auto()
    else:
        print("アームの姿勢を変えて止めたら Enter（記録）。15〜20 回。向きも変えること。終わったら q + Enter")
        while input("> ").strip() != "q":
            node.record()
    node.solve()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

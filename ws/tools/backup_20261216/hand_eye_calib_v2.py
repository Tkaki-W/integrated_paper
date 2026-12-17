#!/usr/bin/env python3
"""ハンドアイ校正（カメラが手先に付いている：eye-in-hand）
  机に ChArUco ボード（7x5、マス10mm、マーカー7.5mm、DICT_4X4_50。印刷したPDFの実寸）を置き、アームの姿勢を変えながら記録する
  使い方（MoveIt かアームのドライバと、カメラを起動しておく）:
    python3 /ws/tools/hand_eye_calib.py
    → 姿勢を変えて止める → Enter（記録）。15〜20回。終わったら q + Enter
  記録するもの: 手先の位置（tf: link_base → link_eef）と、カメラから見たボードの位置（画像から）
  出すもの: link_eef → camera_link（extrinsics.yaml の camera_mount にそのまま書ける形）
"""
import math
import os
import threading

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

NS = "/camera/camera"
BASE, EEF = "link_base", "link_eef"
# camera_link → 光学フレーム（rs_tcp_node・公式ドライバと同じ）
Q_LINK_OPT = (-0.5, 0.5, -0.5, 0.5)


def q2m(q):
    # クォータニオン (x, y, z, w) → 回転行列
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def m2rpy(R):
    # 回転行列 → URDF の rpy（x→y→z の順に回す）
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    return math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])


def T(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, np.ravel(t)
    return M


class Calib(Node):
    def __init__(self):
        super().__init__("hand_eye_calib")
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.img, self.K, self.D = None, None, None
        self.create_subscription(Image, NS + "/color/image_rect_raw", self.on_img, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, NS + "/color/camera_info", self.on_info, qos_profile_sensor_data)
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.board = cv2.aruco.CharucoBoard((7, 5), 0.010, 0.0075, d)
        self.det = cv2.aruco.CharucoDetector(self.board)
        self.samples = []   # (T_base_eef, T_cam_board)

    def on_img(self, m):
        self.img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)

    def on_info(self, m):
        self.K, self.D = np.array(m.k).reshape(3, 3), np.array(m.d)

    def board_pose(self):
        # 画像からボードのコーナーを見つけ、カメラから見たボードの位置・向きを出す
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
            return
        Tcb, n = self.board_pose()
        if Tcb is None:
            print(f"  ボードが見つかりません（コーナー {n} 個）。ボード全体が映るようにしてください")
            return
        try:
            tr = self.tf.lookup_transform(BASE, EEF, Time()).transform
        except Exception as e:
            print(f"  アームの位置が取れません（MoveIt かアームのドライバは動いていますか？）: {e}")
            return
        q, p = tr.rotation, tr.translation
        Tbe = T(q2m((q.x, q.y, q.z, q.w)), (p.x, p.y, p.z))
        self.samples.append((Tbe, Tcb))
        print(f"  {len(self.samples)} 個目を記録（コーナー {n} 個、ボードまで {np.linalg.norm(Tcb[:3, 3]) * 1000:.0f} mm）")

    def solve(self):
        if len(self.samples) < 5:
            print("5 個以上記録してください")
            return
        Rg = [s[0][:3, :3] for s in self.samples]
        tg = [s[0][:3, 3] for s in self.samples]
        Rc = [s[1][:3, :3] for s in self.samples]
        tc = [s[1][:3, 3] for s in self.samples]
        for name, meth in (("Tsai", cv2.CALIB_HAND_EYE_TSAI), ("Park", cv2.CALIB_HAND_EYE_PARK)):
            R, t = cv2.calibrateHandEye(Rg, tg, Rc, tc, method=meth)
            Teo = T(R, t)                                   # link_eef → 光学フレーム
            Tel = Teo @ np.linalg.inv(T(q2m(Q_LINK_OPT), (0, 0, 0)))   # link_eef → camera_link
            # 確かめ：どの姿勢から見ても、ボードは台座から見て同じ場所にあるはず → ばらつき [mm]
            pts = np.array([(s[0] @ Teo @ s[1])[:3, 3] for s in self.samples]) * 1000
            spread = np.linalg.norm(pts - pts.mean(axis=0), axis=1)
            r, p, y = m2rpy(Tel[:3, :3])
            print(f"\n[{name}] ボードの位置のばらつき：平均 {spread.mean():.1f} mm、最大 {spread.max():.1f} mm")
            print("camera_mount:")
            print(f"  xyz: [{Tel[0, 3]:.4f}, {Tel[1, 3]:.4f}, {Tel[2, 3]:.4f}]")
            print(f"  rpy: [{r:.6f}, {p:.6f}, {y:.6f}]")
        os.makedirs("/ws/logs", exist_ok=True)
        np.save("/ws/logs/handeye_samples.npy", np.array([np.stack(s) for s in self.samples]))
        print("\n記録は /ws/logs/handeye_samples.npy に保存しました")


def main():
    rclpy.init()
    node = Calib()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print("アームの姿勢を変えて止めたら Enter（記録）。15〜20 回。終わったら q + Enter")
    while True:
        s = input("> ").strip()
        if s == "q":
            node.solve()
            break
        node.record()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

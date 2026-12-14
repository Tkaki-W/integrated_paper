# D405 で撮る（カメラという機械だけ。YOLO も形の計算も知らない）
#
#   D405Camera     : 起動（センサー設定を毎回デフォルトに戻す）・n 枚撮って深度を中央値で合成・止める
#   pixel_to_point : 画素 ＋ 距離 → 3 次元の点 [mm]（座標の変換はここだけ）
#
# 座標系: 「計測座標系」（右手系、単位 mm、原点 = D405 のカメラ原点）
#   X: 画像の右向き   Y: 画像の上向き   Z: 光軸の逆向き（皮膚 → カメラ = 上向き）
#   RealSense のカメラ座標 (Xc, Yc, Zc) とは X = Xc, Y = -Yc, Z = -Zc の関係。
#
#            Z（上 = カメラ側）
#            ^   Y（画像の上）
#            |  /
#   カメラ → o------> X（画像の右）
#            |
#            v 光軸（カメラは真下を見ている）
#      ~~~~~ 皮膚 ~~~~~  ← 腫瘍はカメラの下なので Z は負（距離 100mm なら Z ≈ -100）
import warnings
from dataclasses import dataclass
import numpy as np

from palpation_perception import config

DEPTH_MIN_M, DEPTH_MAX_M = config.DEPTH_RANGE_M     # これ以外の深度は無効扱い [m]


@dataclass
class Intrinsics:
    # カメラの内部パラメータ（ピンホールモデル、歪みは無視）
    fx: float
    fy: float
    ppx: float
    ppy: float
    width: int = 0
    height: int = 0


def intrinsics_from_camera_info(info):
    # ROS の sensor_msgs/CameraInfo → Intrinsics（K = [fx 0 cx; 0 fy cy; 0 0 1]）
    return Intrinsics(info.k[0], info.k[4], info.k[2], info.k[5], info.width, info.height)


def median_of_frames(depth_list):
    # 0（無効）を除いた画素ごとの中央値。全フレームで無効なら 0 のまま
    stack = np.stack(depth_list).astype(np.float32)
    stack[stack <= 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # 全部 nan の画素の警告を消す
        depth_m = np.nanmedian(stack, axis=0)
    return np.nan_to_num(depth_m, nan=0.0)


def pixel_to_point(px, py, depth_mm, intr):
    # 画素 (px, py) と深度 [mm] → 計測座標系の 3D 点 [mm]
    #   X = (px - ppx) d / fx,  Y = -(py - ppy) d / fy,  Z = -d
    # 配列をまとめて渡せる（戻り値は最後の軸が XYZ）。depth_mm = 1 なら視線の方向になる
    px, py, depth_mm = np.broadcast_arrays(px, py, depth_mm)
    return np.stack([(px - intr.ppx) * depth_mm / intr.fx,
                     -(py - intr.ppy) * depth_mm / intr.fy,
                     -depth_mm.astype(np.float64)], axis=-1)

# 計測の設定値（D405・YOLO・精密計測）
import os

from ament_index_python.packages import get_package_share_directory

DEPTH_RANGE_M = (0.05, 0.50)   # これ以外の深度は無効扱い [m]
OBB_MODEL_PATH = os.path.join(get_package_share_directory("palpation_perception"), "models", "yolo_obb.pt")
CONF_THR = 0.25                # これ未満の検出は捨てる
N_AVG_APPROACH = 5             # find_tumor: 何フレームの深度を中央値で合成するか
N_AVG_MEASURE = 10             # precise_measure: 同じく（多いほどノイズが減るが遅い）
INNER_RATIO = 0.5              # 距離は楕円をこの倍率で縮めた内側の深度の中央値で決める
N_MEASURE = 3                  # 何回測って中央値をとるか
SKIN_ANGLE_WARN = 10.0         # 皮膚の傾きがこれ [deg] を超えたら注意
SPREAD_WARN = 0.5              # 何回か測った R・r のばらつきがこれ [mm] を超えたら注意
# 画像と数値の保存先。コンテナでは /ws/logs（Windows の 統合_ROS\ws\logs から見える）
LOG_DIR = os.environ.get("PALPATION_LOG_DIR",
                         "/ws/logs" if os.path.isdir("/ws") else os.path.expanduser("~/.ros/palpation_logs"))

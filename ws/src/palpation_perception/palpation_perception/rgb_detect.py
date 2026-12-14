# カラー画像（RGB）で腫瘍を見つける（YOLO の OBB ＝ 回転した四角を、楕円として扱う）
#
#   load_yolo()      : YOLO のモデルを読み込む
#   find_tumor()     : 1 枚の画像から、腫瘍の楕円・距離・光軸からのずれ を出す（Detection）
#   minor_axis_deg() : 楕円の短軸の向き      aspect() : 楕円の 長軸 ÷ 短軸
#   mean_axis_angle(): 何回か見た短軸の向きの平均
#   draw()           : ログの画像（光軸・楕円・ずれ・距離）
#
# ※ 距離だけは深度を使う（楕円の内側の深度の中央値。ellipse_depth_mm）。形の計算は depth_shape.py
from dataclasses import dataclass
import os
import numpy as np
import cv2

from palpation_perception import config
from palpation_perception.frames import pixel_to_point, DEPTH_MIN_M, DEPTH_MAX_M


@dataclass
class Detection:
    # find_tumor() の戻り値
    offset_mm: tuple       # 光軸から腫瘍中心までのずれ (X, Y) [mm]
    distance_mm: float     # カメラから腫瘍までの距離 [mm]（楕円の内側の深度の中央値）
    ellipse: tuple         # 楕円 ((中心 cx, cy), (幅, 高さ), 角度[deg]) [px]。cv2.ellipse にそのまま渡せる
    bbox: tuple            # 楕円の外接矩形 (x1, y1, x2, y2) [px]。depth_shape.analyze に渡す
    conf: float            # YOLO の信頼度

    def to_dict(self):
        # ログ保存用
        return {"offset_mm": list(self.offset_mm),
                "distance_mm": self.distance_mm,
                "ellipse": [list(self.ellipse[0]), list(self.ellipse[1]), self.ellipse[2]],
                "bbox": list(self.bbox),
                "conf": self.conf}


def load_yolo():
    from ultralytics import YOLO
    if not os.path.exists(config.OBB_MODEL_PATH):
        raise FileNotFoundError(f"OBB モデルが見つかりません: {config.OBB_MODEL_PATH}")
    return YOLO(config.OBB_MODEL_PATH)


def find_tumor(model, color, depth_m, intr):
    # 腫瘍を 1 つ見つけて Detection を返す。見つからなければ None
    # ① YOLO（OBB）で一番信頼度の高い楕円を選ぶ
    result = model(color, verbose=False, conf=config.CONF_THR)[0]
    if result.obb is None or len(result.obb) == 0:
        return None
    best = int(np.argmax(result.obb.conf.cpu().numpy()))
    cx, cy, w, h, rot = result.obb.xywhr[best].cpu().numpy().tolist()
    x1, y1, x2, y2 = result.obb.xyxy[best].cpu().numpy().tolist()
    ellipse = ((cx, cy), (w, h), float(np.degrees(rot)))

    # ② 楕円の内側の深度から距離を決める
    distance_mm = ellipse_depth_mm(depth_m, ellipse)
    if distance_mm is None:
        return None

    # ③ 楕円中心の画素と距離 → 光軸からのずれ [mm]
    X, Y, _ = pixel_to_point(cx, cy, distance_mm, intr)

    return Detection(offset_mm=(float(X), float(Y)),
                     distance_mm=distance_mm,
                     ellipse=ellipse,
                     bbox=(x1, y1, x2, y2),
                     conf=float(result.obb.conf[best]))


def ellipse_depth_mm(depth_m, ellipse):
    # 楕円を INNER_RATIO 倍に縮めた範囲の深度の中央値 [mm]。有効な深度が無ければ None
    (cx, cy), (w, h), angle = ellipse
    mask = np.zeros(depth_m.shape, np.uint8)
    inner = ((cx, cy), (w * config.INNER_RATIO, h * config.INNER_RATIO), angle)
    cv2.ellipse(mask, inner, 255, -1)
    values = depth_m[mask > 0]
    values = values[(values > DEPTH_MIN_M) & (values < DEPTH_MAX_M)]
    if len(values) == 0:
        return None
    return float(np.median(values) * 1000)


def aspect(ellipse):
    # 楕円の 長軸 ÷ 短軸（1 なら円。球で 1.05 くらい）
    (_, _), (w, h), _ = ellipse
    return max(w, h) / min(w, h)


def minor_axis_deg(ellipse):
    # YOLO（OBB）の楕円の短軸の向き [deg]。計測座標（X: 画像の右、Y: 画像の上）で +X から +Y 向きが正、-90〜90
    # OBB の角度は「幅 w の辺が画像の (cos, sin) の向き」（画像の y は下向き）。計測座標では Y が上なので sin の符号が逆
    (_, _), (w, h), deg = ellipse
    t = np.radians(deg)
    dx, dy = (np.cos(t), np.sin(t)) if w <= h else (-np.sin(t), np.cos(t))   # 短いほうの辺の向き（画像）
    return float((np.degrees(np.arctan2(-dy, dx)) + 90) % 180 - 90)


def mean_axis_angle(angles_deg):
    # 「軸の向き」の平均 [deg]、-90〜90。軸は 180° 回すと同じ向きなので、-89° と +89° の平均は ±90° になるようにする
    # （角度を 2 倍して平均してから半分に戻す）
    a = np.radians(np.array(angles_deg) * 2)
    mean = float(np.degrees(np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a)))) / 2)
    return (mean + 90) % 180 - 90


def draw(image, det, intr):
    # 光軸（赤い十字）と、検出した楕円・ずれ・距離を描く
    out = image.copy()
    ox, oy = int(round(intr.ppx)), int(round(intr.ppy))
    cv2.line(out, (ox - 15, oy), (ox + 15, oy), (0, 0, 255), 2)
    cv2.line(out, (ox, oy - 15), (ox, oy + 15), (0, 0, 255), 2)
    if det is None:
        cv2.putText(out, "not found", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return out
    cx, cy = int(round(det.ellipse[0][0])), int(round(det.ellipse[0][1]))
    cv2.ellipse(out, det.ellipse, (0, 255, 0), 2)
    cv2.circle(out, (cx, cy), 4, (255, 0, 0), -1)
    cv2.line(out, (ox, oy), (cx, cy), (0, 255, 255), 1)      # 光軸 → 腫瘍中心
    lines = [f"conf {det.conf:.2f}",
             f"X {det.offset_mm[0]:+.1f} mm  Y {det.offset_mm[1]:+.1f} mm",
             f"distance {det.distance_mm:.1f} mm"]
    for k, text in enumerate(lines):
        cv2.putText(out, text, (10, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return out

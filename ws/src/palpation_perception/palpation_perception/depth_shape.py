# 深度から腫瘍の形を測る（1 枚の深度画像 → 高さマップ → 中心 → 十字プロファイル）
# カメラもアームも使わない計算だけ。保存した npz からでも同じ計算ができる
#
# 流れ（上から順に読めば追えるように並べている）
#   ① 解析範囲    make_roi()          : YOLO の bbox のまわりの画素を 3 次元の点 [mm] にする
#   ② 皮膚平面    fit_skin_plane()    : 腫瘍のまわりの皮膚に平面をフィット
#   ③ 高さマップ  make_height_map()   : 皮膚平面からの高さ
#   ④ 腫瘍マスク  make_tumor_mask()   : 高さがしきい値を超える領域（②〜④は腫瘍を除いてもう一度やり直す）
#   ⑤ 中心        fit_ellipse_on_plane(): 腫瘍の輪郭を皮膚平面上の mm 座標にして楕円フィット → だいたいの中心
#   まとめ        analyze()           : ①〜⑤ をまとめて dict で返す
#   ⑥ プロファイル cross_profile()     : 強化学習の観測と同じ十字プロファイル（短軸 17 点・長軸 23 点）
#   （R・r・中心の補正は、このプロファイルから camera_core.py で出す。強化学習の estimate と同じ計算）
#
# 記号
#   n, d   : 皮膚平面 n・p + d = 0（n は単位法線でカメラ側向き = Z 成分が正）
#   h      : 皮膚平面からの高さ = n・p + d [mm]（盛り上がりが正）
#   (u, v) : 皮膚平面上に張った 2 次元の座標 [mm]

import warnings
import numpy as np
import cv2

from palpation_perception.frames import pixel_to_point, DEPTH_MIN_M, DEPTH_MAX_M
# プロファイルの点の位置は、強化学習と同じもの（hand_sim/ は Mojuco からのコピー）
from hand_sim.observation import U as PROFILE_U, V as PROFILE_V   # 短軸 17 点・長軸 23 点

# ① 解析範囲 ② 皮膚平面
ROI_SCALE = 1.6             # 解析範囲 = bbox 中心 ±(bbox 半幅 × これ)。大きいとファントムの台からはみ出して机を皮膚と取る（BBOX_EXPAND より大きくする）
ROI_MIN_MM = 22.0           # ただし最低 ±22mm（プロファイルで ±16mm 読むため）
BBOX_EXPAND = 1.4           # 1 回目の平面フィットでは bbox をこの倍率で広げた外側だけ使う
RANSAC_THR_MM = 0.5         # RANSAC で「平面上」とみなす距離 [mm]
RANSAC_ITERS = 300          # RANSAC の試行回数
RANSAC_SEED = 0             # 乱数の種（毎回同じ結果になるように固定）
MASK_DILATE_MM = 1.5        # 2 回目の平面フィットで腫瘍マスクを広げて除外する幅 [mm]

# ③ 高さマップ
MEDIAN_KSIZE = 5            # 高さマップを平滑化するメディアンフィルタの大きさ [px]

# ④ 腫瘍マスク: 高さ > max(0.5mm, 0.08 × 暫定の高さ) の所を腫瘍とみなす
EDGE_THR_MIN_MM = 0.5
EDGE_THR_RATIO = 0.08

# ⑤ 楕円
MIN_CONTOUR_PTS = 20        # 楕円フィットに必要な輪郭点の数

# ⑥ 十字プロファイル（強化学習と同じ読み方）
PROFILE_BAND = (-1.0, 0.0, 1.0)     # 線の幅 ±1 の帯（3 本の線の平均）
PROFILE_RADIUS = 0.5                # 各読み取り点から面内 0.5mm 以内の画素の高さの平均を読む
PROFILE_LOW_MM = -2.0               # これより低い点は皮膚の外（ファントムの台の外の机など）なので nan にする


# ============================================================
# ① 解析範囲
# ============================================================
def make_roi(depth_m, intr, bbox):
    # bbox 中心 ±max(bbox 半幅 × ROI_SCALE, 22mm 相当) を解析範囲（ROI）にして、各画素を 3D 点にする
    # 戻り値: ROI (x0, y0, x1, y1) [px]、3D 点 points (H, W, 3) [mm]（無効は nan）、1 画素あたりの mm
    img_h, img_w = depth_m.shape
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

    # bbox 中心付近の深度から 1 画素が何 mm かを見積もる
    win = max(3, int(0.1 * (x2 - x1)))
    patch = depth_m[max(0, int(cy) - win):int(cy) + win + 1, max(0, int(cx) - win):int(cx) + win + 1]
    patch = patch[(patch > DEPTH_MIN_M) & (patch < DEPTH_MAX_M)]
    if len(patch) == 0:
        return None, None, None
    mm_per_px = np.median(patch) * 1000 / intr.fx

    half = max(max(x2 - x1, y2 - y1) / 2 * ROI_SCALE, ROI_MIN_MM / mm_per_px)
    x0, x1r = max(0, int(cx - half)), min(img_w, int(cx + half) + 1)
    y0, y1r = max(0, int(cy - half)), min(img_h, int(cy + half) + 1)

    depth_mm = depth_m[y0:y1r, x0:x1r].astype(np.float64) * 1000
    depth_mm[(depth_mm < DEPTH_MIN_M * 1000) | (depth_mm > DEPTH_MAX_M * 1000)] = np.nan
    px, py = np.meshgrid(np.arange(x0, x1r), np.arange(y0, y1r))
    points = pixel_to_point(px, py, depth_mm, intr)
    return (x0, y0, x1r, y1r), points, mm_per_px


# ============================================================
# ② 皮膚平面のフィット（RANSAC → 最小二乗）
# ============================================================
def fit_skin_plane(points_xyz):
    # 点群 (N, 3) に平面 n・p + d = 0 をフィットする。戻り値: n, d, 残差 RMSE [mm]
    # RANSAC: ランダムに 3 点選んで平面を作り、その平面に近い点が一番多いものを採用する
    #   （腫瘍の裾やノイズなどの外れ値に引っ張られない）
    # その後、採用した平面に近い点（インライア）だけで最小二乗フィットし直して精度を上げる
    pts = points_xyz[~np.isnan(points_xyz[:, 2])]
    if len(pts) < 50:
        return None
    rng = np.random.default_rng(RANSAC_SEED)
    # 評価は最大 20000 点に間引いて速くする
    sample = pts if len(pts) <= 20000 else pts[rng.choice(len(pts), 20000, replace=False)]

    best_n, best_d, best_count = None, None, -1
    for _ in range(RANSAC_ITERS):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        d = -n @ a
        count = np.sum(np.abs(sample @ n + d) < RANSAC_THR_MM)
        if count > best_count:
            best_n, best_d, best_count = n, d, count

    # 最小二乗: 重心を通り、点のばらつきが一番小さい方向（SVD の最後の特異ベクトル）が法線
    inliers = pts[np.abs(pts @ best_n + best_d) < RANSAC_THR_MM]
    centroid = inliers.mean(axis=0)
    n = np.linalg.svd(inliers - centroid, full_matrices=False)[2][-1]
    d = -n @ centroid
    if n[2] < 0:          # 法線はカメラ側（+Z）を向く向きにそろえる
        n, d = -n, -d
    rmse = float(np.sqrt(np.mean((inliers @ n + d) ** 2)))
    return n, d, rmse


# ============================================================
# ③ 高さマップ
# ============================================================
def make_height_map(points, n, d):
    # 各画素の皮膚平面からの高さ h = n・p + d と、
    # それを 5x5 メディアンフィルタで平滑化したもの（無効画素は除いて中央値）を返す
    height = points @ n + d
    pad = MEDIAN_KSIZE // 2
    padded = np.pad(height, pad, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (MEDIAN_KSIZE, MEDIAN_KSIZE))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        height_smooth = np.nanmedian(windows, axis=(2, 3))
    return height, height_smooth


# ============================================================
# ④ 腫瘍マスク
# ============================================================
def edge_threshold(height_smooth, search_area):
    # 腫瘍とみなす高さのしきい値 = max(0.5mm, 0.08 × 暫定 R)
    # 暫定 R = search_area の中の高さの最大値
    provisional_R = np.nanmax(np.where(search_area, height_smooth, np.nan))
    return max(EDGE_THR_MIN_MM, EDGE_THR_RATIO * provisional_R)


def make_tumor_mask(height_smooth, edge_thr, center_px):
    # 高さ > edge_thr の連結成分のうち、bbox 中心を含むもの（無ければ一番近いもの）を腫瘍とする
    above = np.nan_to_num(height_smooth, nan=-1.0) > edge_thr
    above = cv2.morphologyEx(above.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n_labels, labels = cv2.connectedComponents(above)
    if n_labels <= 1:
        return None
    cx, cy = center_px
    label = labels[cy, cx] if (0 <= cy < labels.shape[0] and 0 <= cx < labels.shape[1]) else 0
    if label == 0:
        ys, xs = np.nonzero(labels)
        nearest = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
        label = labels[ys[nearest], xs[nearest]]
    mask = (labels == label).astype(np.uint8)
    # 中の穴（欠損画素など）を埋める: 外周の輪郭を塗りつぶす
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(mask, contours, -1, 1, thickness=cv2.FILLED)
    return mask.astype(bool)


# ============================================================
# ⑤ 皮膚平面上の座標と、輪郭の楕円の中心
# ============================================================
def plane_axes(n):
    # 皮膚平面上の 2 次元座標 (u, v) の軸: e_u = カメラ X 軸を平面に射影した方向、e_v = n × e_u
    e_u = np.array([1.0, 0.0, 0.0]) - n[0] * n
    e_u = e_u / np.linalg.norm(e_u)
    e_v = np.cross(n, e_u)
    return e_u, e_v


def contour_on_plane(mask, points, roi, intr, origin, e_u, e_v):
    # 腫瘍マスクの輪郭画素を 3D 点にして、皮膚平面に真下（法線方向）から落とした (u, v) [mm] にする
    # 戻り値: 輪郭点の (u, v) (N, 2)
    x0, y0 = roi[0], roi[1]
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=len).reshape(-1, 2)     # (N, 2) の (列, 行)、ROI 内の画素番号
    cols, rows = contour[:, 0], contour[:, 1]
    depth_mm = -points[rows, cols, 2]
    ok = ~np.isnan(depth_mm)

    # 輪郭画素の中心は本当の境目より平均 0.5 画素内側にあるので、マスクの重心から外向きに 0.5 画素ずらす
    #（これが無いと幅が 0.3〜0.5mm 小さく出る）
    mask_rows, mask_cols = np.nonzero(mask)
    outward = contour - np.array([mask_cols.mean(), mask_rows.mean()])
    outward = outward / np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-9)
    px = cols + x0 + 0.5 * outward[:, 0]
    py = rows + y0 + 0.5 * outward[:, 1]

    p = pixel_to_point(px[ok], py[ok], depth_mm[ok], intr)
    return np.stack([(p - origin) @ e_u, (p - origin) @ e_v], axis=1)


def fit_ellipse_on_plane(contour_uv):
    # 輪郭点 (N, 2) [mm]（皮膚平面上の座標）に楕円をフィットする
    # 画素座標でなく平面上の mm 座標でフィットするのは、皮膚の傾きや遠近で形がゆがまないようにするため
    # 戻り値: 楕円の中心 (u, v) [mm]（向き・大きさは使わない。向きはハンドの向き、形はプロファイルで出す）
    if len(contour_uv) < MIN_CONTOUR_PTS:
        return None
    # cv2.fitEllipse は float32 なので 0.01mm 単位にしてから渡す
    (cu, cv_), (len_a, len_b), _ = cv2.fitEllipse((contour_uv * 100).astype(np.float32))
    if not (np.isfinite(len_a) and np.isfinite(len_b) and len_a > 0 and len_b > 0):
        return None
    return np.array([cu, cv_]) / 100


# ============================================================
# まとめ（①〜⑤）
# ============================================================
def analyze(depth_m, intr, bbox):
    # bbox（YOLO の外接矩形）のまわりを解析して dict を返す。失敗したら None
    bbox = tuple(float(v) for v in bbox)
    roi, points, mm_per_px = make_roi(depth_m, intr, bbox)
    if roi is None:
        return None
    x0, y0, x1, y1 = roi
    bx1, by1, bx2, by2 = bbox
    center_px = (int((bx1 + bx2) / 2) - x0, int((by1 + by2) / 2) - y0)   # bbox 中心（ROI 内の画素）
    valid = ~np.isnan(points[:, :, 2])

    # ② 1 回目の皮膚平面: bbox を 1.4 倍に広げた矩形の「外側」だけでフィット
    half_w, half_h = (bx2 - bx1) / 2 * BBOX_EXPAND, (by2 - by1) / 2 * BBOX_EXPAND
    px, py = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    inside_box = (np.abs(px - (bx1 + bx2) / 2) < half_w) & (np.abs(py - (by1 + by2) / 2) < half_h)
    plane = fit_skin_plane(points[valid & ~inside_box])
    if plane is None:
        return None
    n, d, _ = plane

    # ③④ 高さマップと腫瘍マスク（1 回目）
    height, height_smooth = make_height_map(points, n, d)
    edge_thr = edge_threshold(height_smooth, inside_box)
    mask = make_tumor_mask(height_smooth, edge_thr, center_px)
    if mask is None:
        return None

    # ②'③'④' 腫瘍マスクを 1.5mm 広げた所を除いた ROI 全体で平面を取り直し、もう一度
    #   （bbox の外側だけより使える点が多く、腫瘍の裾も確実に除けるので平面が正確になる）
    k = 2 * int(round(MASK_DILATE_MM / mm_per_px)) + 1
    near_tumor = cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    plane = fit_skin_plane(points[valid & ~near_tumor])
    if plane is None:
        return None
    n, d, _ = plane
    height, height_smooth = make_height_map(points, n, d)
    edge_thr = edge_threshold(height_smooth, near_tumor)
    mask = make_tumor_mask(height_smooth, edge_thr, center_px)
    if mask is None:
        return None

    # 皮膚平面上の座標 (u, v): 原点 origin は頂点（平滑化した高さが最大の画素）の視線と皮膚平面の交点
    e_u, e_v = plane_axes(n)
    apex_y, apex_x = np.unravel_index(np.argmax(np.where(mask, height_smooth, -np.inf)), mask.shape)
    ray = pixel_to_point(apex_x + x0, apex_y + y0, 1.0, intr)   # 頂点の画素を通る視線の方向
    origin = ray * (-d / (n @ ray))
    plane_u, plane_v = (points - origin) @ e_u, (points - origin) @ e_v   # 各画素の面内座標 [mm]

    # ⑤ 輪郭を皮膚平面上の (u, v) にして楕円フィット → だいたいの中心
    #   （ゲル指側の位置は、このあと camera_core.py でプロファイルの円の中心で直す）
    contour_uv = contour_on_plane(mask, points, roi, intr, origin, e_u, e_v)
    center_uv = fit_ellipse_on_plane(contour_uv)
    if center_uv is None:
        return None
    center = origin + center_uv[0] * e_u + center_uv[1] * e_v

    return dict(
        normal=n,                        # 皮膚の単位法線（カメラ側向き）
        height=height,                   # 各画素の皮膚からの高さ [mm]（ROI の大きさの画像、無効は nan）
        e_u=e_u, e_v=e_v,                # 皮膚平面上の座標軸（3D）
        plane_u=plane_u, plane_v=plane_v,  # 各画素の皮膚平面上の座標 [mm]
        center=center,                   # 腫瘍の輪郭の楕円の中心（3D、皮膚平面上）
        center_uv=center_uv,             # 同じ中心の (u, v)
    )


# ============================================================
# ⑥ 十字プロファイル（ハンドの向きで切る）
# ============================================================
def hand_axes_uv(analysis, dirs):
    # ハンドの向き dirs＝(ゲル指側, 指先側)（計測座標の 3 次元ベクトル。camera.hand_axes_camera()）を、
    # 皮膚平面上の (u, v) 座標の単位ベクトル（2 次元）にする。戻り値: (短軸 ＝ ゲル指側, 長軸 ＝ 指先側)
    # 手首を回して短軸に合わせたあとは、ゲル指側 ≒ 腫瘍の短軸（YOLO の楕円）
    d_min = np.array([dirs[0] @ analysis["e_u"], dirs[0] @ analysis["e_v"]])
    d_min = d_min / np.linalg.norm(d_min)
    d_maj = np.array([-d_min[1], d_min[0]])                 # 皮膚の平面の上で短軸に垂直
    if d_maj @ np.array([dirs[1] @ analysis["e_u"], dirs[1] @ analysis["e_v"]]) < 0:
        d_maj = -d_maj                                       # 指先側が＋になる向きに
    return d_min, d_maj


def cross_profile(analysis, dirs):
    # 強化学習と同じ十字プロファイル（短軸 17 点、長軸 23 点）を、ハンドの向きで D405 の解析結果から作る
    # 各点 = 線の幅 ±1 の 3 本の線の上の値の平均。1 本の線の値 = 面内 PROFILE_RADIUS 以内の画素の高さの平均
    # 測れなかった点は nan
    center_uv = analysis["center_uv"]
    d_min, d_maj = hand_axes_uv(analysis, dirs)
    h = analysis["height"]
    ok = np.isfinite(h)
    pu, pv, hh = analysis["plane_u"][ok], analysis["plane_v"][ok], h[ok]

    def read(offsets, along, across):
        out = []
        for off in offsets:
            vals = []
            for b in PROFILE_BAND:
                q = np.asarray(center_uv) + off * along + b * across
                near = (pu - q[0]) ** 2 + (pv - q[1]) ** 2 <= PROFILE_RADIUS ** 2
                if near.any():
                    vals.append(hh[near].mean())
            out.append(np.mean(vals) if vals else np.nan)
        out = np.array(out)
        out[out < PROFILE_LOW_MM] = np.nan    # 皮膚の外（強化学習の観測では nan は 0 ＝ 平らな皮膚と同じ）
        return out

    return read(PROFILE_U, d_min, d_maj), read(PROFILE_V, d_maj, d_min)

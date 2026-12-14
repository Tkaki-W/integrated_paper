"""観測：十字の高さプロファイル（深度カメラの代わり）と、そこから求める楕円・球の式の値。単位 mm。

座標（プロファイルの向き）：u＝短軸方向（ゲル指側が＋）、v＝長軸方向（指先側が＋）。
推定した腫瘍の中心と向き（キャリブレーションのずれ・向きの誤差を含む）を原点にとる。

実機（D405、卒論/統合/section.py の cross_profile）に合わせていること（2026/11/29、φ25 の実機データで確認）
  ・側面が急なところは測れない：D405 は傾きが約60°より急な面の深度が取れない（腫瘍のすそ、高さ0〜10mm が抜けて
    プロファイルが崖のようになる）。シミュレーションでも傾き max_slope より急な点は nan（測れない）にする
  ・測れなかった点は nan のまま返す。estimate は nan を飛ばして計算し、方策に入れるときは 0 で埋める（env.py の nan_to_num）。
    実機でも同じ決まり（nan → 0）にする
  ・r・R は短軸17点への円フィット（circle_fit.py、実機と同じ関数）。実機の深度ノイズは各点 σ 0.03〜0.3mm だった
"""
import math

import numpy as np

from .baseline import radius_from_profile
from .circle_fit import fit_upper_part

U = np.arange(-16, 16.01, 2.0)   # 短軸方向 17点
V = np.arange(-33, 33.01, 3.0)   # 長軸方向 23点（長軸の半径は最大31.25（b 12.5 × a/b 2.5）なので ±33 まで測る）
BAND = (-1.0, 0.0, 1.0)          # 線の幅 ±1 の帯を平均
EDGE = 1.0                       # これより高ければ「腫瘍の上」とみなす（幅を測るとき）
MAX_SLOPE = 60.0                 # これより急な面 [度] は測れない（実機の D405。乱数を入れないときの値）
R_RANGE = (3.0, 30.0)            # 円フィットの r がこの範囲の外なら失敗とみなし、前のやり方（幅と最大値）に戻す

# 方策の入出力（env.py・実機の 統合/grasp.py で共通）
N_ACTOR, N_PRIV = len(U) + len(V) + 6, 8      # Actor：プロファイル＋（r, R, s, θ, a, b）、Critic だけ：8個
# 行動 [-1,1] → 指の長さ方向・はさむ方向・高さ [mm]、ロール [度]。ほかの run の方策を使うときは、その run の値に戻す
#   run8 まで (3, 3, 2, 10)、run9 (5, 5, 3, 10)、run10・run11 (8, 6, 3, 10)（細長い楕円体で補正が上限に張り付いていたため広げた）
ACT_SCALE = np.array([8.0, 6.0, 3.0, 10.0])


def _ellipsoid_height(e, x, y, max_slope=90.0):
    """中心 (0, 0) の楕円体（短軸＝x・長軸＝y）の、点 (x, y) での高さ（皮膚から、上から見えるところだけ）。
    腫瘍の面の傾きが max_slope [度] より急なら nan（測れない）"""
    q = 1 - (x / e.b) ** 2 - (y / e.a) ** 2
    if q <= 0:
        return 0.0                                           # 腫瘍の外＝皮膚
    z = e.center_z + e.c * math.sqrt(q)
    if z <= 0:
        return 0.0                                           # 皮膚の下に埋まっている部分＝皮膚
    sq = math.sqrt(q)
    grad = math.hypot(e.c * x / (e.b ** 2 * sq), e.c * y / (e.a ** 2 * sq))
    return z if math.degrees(math.atan(grad)) <= max_slope else math.nan


def height(t, x, y, max_slope=90.0):
    """世界の点 (x, y) での高さ。腫瘍は原点"""
    return _ellipsoid_height(t, x, y, max_slope)


def profile(t, center, yaw_deg, rng=None, sigma=0.0, drop=0.0, max_slope=MAX_SLOPE):
    """十字の高さプロファイル（短軸17点, 長軸23点）。ノイズ・欠けつき。測れなかった点は nan
    各点は帯の3本の線のうち測れた線の平均（実機の cross_profile と同じ）"""
    yaw = math.radians(yaw_deg)
    eu = np.array([math.cos(yaw), math.sin(yaw)])          # 短軸（ゲル指側）
    ev = np.array([math.sin(yaw), -math.cos(yaw)])         # 長軸（指先側＝ハンドの −y）
    c = np.asarray(center, float)

    def h(u, v):
        p = c + u * eu + v * ev
        return height(t, p[0], p[1], max_slope)

    def mean(vals):
        vals = [x for x in vals if not math.isnan(x)]
        return np.mean(vals) if vals else np.nan

    pu = np.array([mean([h(u, w) for w in BAND]) for u in U])
    pv = np.array([mean([h(w, v) for w in BAND]) for v in V])
    if rng is not None:
        out = []
        for p in (pu, pv):
            p = p + rng.normal(0, sigma, p.shape)
            p[rng.random(p.shape) < drop] = np.nan             # 欠け（たまたま測れなかった点）
            out.append(p)
        pu, pv = out
    return pu, pv


def _width(x, p):
    """プロファイルが EDGE を超えている幅。いちばん高い点からひと続きの範囲だけ数える
    （離れた点がノイズでたまたま EDGE を超えても、腫瘍の一部と思わないように）。
    端は、内側の点の高さの半分になる位置を線形補間で求める（縁が崖でも、なだらかでも偏りが小さい）。nan の点は飛ばす"""
    ok = np.isfinite(p)
    x, p = x[ok], p[ok]
    if len(p) == 0:
        return 0.0
    i0 = i1 = int(np.argmax(p))
    if p[i0] <= EDGE:
        return 0.0
    while i0 > 0 and p[i0 - 1] > EDGE:
        i0 -= 1
    while i1 < len(p) - 1 and p[i1 + 1] > EDGE:
        i1 += 1
    lo = x[i0] if i0 == 0 else np.interp(p[i0] / 2, [p[i0 - 1], p[i0]], [x[i0 - 1], x[i0]])
    hi = x[i1] if i1 == len(x) - 1 else np.interp(p[i1] / 2, [p[i1 + 1], p[i1]], [x[i1 + 1], x[i1]])
    return float(hi - lo)


def estimate(pu, pv):
    """プロファイルから R（てっぺん）、楕円の a・b（見えている半幅）、球の式に入れる r。nan の点は使わない
    R・r：短軸17点に円フィット（circle_fit.fit_upper_part）。失敗したら前のやり方（最大値と幅）"""
    pu, pv = np.asarray(pu, float), np.asarray(pv, float)
    w_b = _width(U, pu)
    a, b = _width(V, pv) / 2, w_b / 2
    fit = fit_upper_part(U, pu)
    if fit is not None and R_RANGE[0] <= fit["r"] <= R_RANGE[1]:
        return fit["R"], fit["r"], a, b
    ok = np.isfinite(pu)
    smooth = np.convolve(np.where(ok, pu, 0.0), np.ones(3) / 3, mode="same")
    R = float(max(smooth.max(), 0.1))
    r = radius_from_profile(w_b, R, R < w_b / 2)          # R < w/2 ⇔ 中心が皮膚より下（埋没50%超）
    return R, r, a, b


def actor_obs(pu, pv, R, r, sr, a, b):
    """Actor の観測（N_ACTOR 個）。すべて10で割る。測れなかった点（nan）は 0（実機でも同じ）"""
    x = np.concatenate([pu, pv, [r, R, sr.s, sr.theta, a, b]]) / 10.0
    return np.nan_to_num(x).astype(np.float32)

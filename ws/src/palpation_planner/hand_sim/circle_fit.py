"""短軸断面の円フィット：断面の上側の点に円を当てはめて、半径 r とてっぺんの高さ R を出す。単位 mm。

使う所は 2 つ（どちらも D405 の短軸プロファイル 17 点に当てる。シミュレーションでも実機でも同じ）:
  observation.estimate     … R・r を出す（強化学習の観測と球の式）
  devices/camera/camera.py … estimate と同じ円の中心のずれ center_s で、腫瘍の中心をゲル指側に直す
numpy だけで動く（MuJoCo なしで import できる）。

なぜ断面か：上面全体に1つの球を当てると、楕円体では長軸方向のゆるい丸みに引っぱられて r が大きく出る
（短軸半径 8 で a/b＝2.0 → r 23）。はさむのは短軸方向なので、短軸の断面だけに円を当てる。
使う点：高さ > MIN_H_RATIO × 最大 の点（下のほうは側面が急で D405 では測れない）
"""
import numpy as np

MIN_H_RATIO = 0.4          # 高さが最大の 0.4 倍より上の点だけ使う
MIN_PTS = 5                # これより点が少なければ失敗
REFINE_ITERS = 10          # 代数的フィットの後、幾何距離で詰める Gauss-Newton の回数


def fit_circle(s, z):
    """点 (s, z) に円をフィットする。戻り値: 中心 (cs, cz), 半径 r, 残差 RMSE。失敗したら None
    1) 代数的フィット: s² + z² = 2 cs s + 2 cz z + k を最小二乗で一発で解く
    2) それを初期値に、円までの距離 |p − c| − r の二乗和を Gauss-Newton で詰める"""
    s, z = np.asarray(s, float), np.asarray(z, float)
    if len(s) < MIN_PTS:
        return None
    ms, mz = s.mean(), z.mean()
    q = np.c_[s - ms, z - mz]                       # 重心を原点にして解く（数値誤差を減らす）
    A = np.c_[2 * q, np.ones(len(q))]
    sol, *_ = np.linalg.lstsq(A, (q ** 2).sum(axis=1), rcond=None)
    c, k = sol[:2], sol[2]
    if k + c @ c <= 0:
        return None
    r = np.sqrt(k + c @ c)
    for _ in range(REFINE_ITERS):
        diff = q - c
        dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-9)
        J = np.c_[-diff / dist[:, None], -np.ones(len(q))]
        step, *_ = np.linalg.lstsq(J, -(dist - r), rcond=None)
        c, r = c + step[:2], r + step[2]
        if np.linalg.norm(step) < 1e-6:
            break
    if not (np.isfinite(r) and r > 0):
        return None
    rmse = float(np.sqrt(np.mean((np.linalg.norm(q - c, axis=1) - r) ** 2)))
    return (float(c[0] + ms), float(c[1] + mz)), float(r), rmse


def fit_upper_part(s, z):
    """高さが最大の MIN_H_RATIO 倍より上の点に円をフィットして dict で返す。nan の点は使わない。失敗したら None
    戻り値：r、R（＝円のてっぺん cz＋r）、center_s、center_z（＜0 なら埋没50%超）、rmse、n_pts、使った点 s・z"""
    s, z = np.asarray(s, float), np.asarray(z, float)
    ok = np.isfinite(s) & np.isfinite(z)
    s, z = s[ok], z[ok]
    if len(z) < MIN_PTS:
        return None
    z_max = np.percentile(z, 99) if len(z) > 50 else z.max()     # 画素が多いときは飛び値を避ける
    use = z > MIN_H_RATIO * z_max
    fit = fit_circle(s[use], z[use])
    if fit is None:
        return None
    (cs, cz), r, rmse = fit
    return dict(r=r, R=cz + r, center_s=cs, center_z=cz, rmse=rmse, n_pts=int(use.sum()),
                s=s[use], z=z[use])

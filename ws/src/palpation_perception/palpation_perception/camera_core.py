# カメラの窓口: D405 で腫瘍を見つける・測る（perception_node はこの Camera だけを使う）
# カメラの座標で測るだけで、アームのことは知らない（アームの座標へは tf で直す）
#
# 使い方
#   cam = Camera(RosFrames(node))
#   det = cam.find_tumor()                     # 腫瘍はどこ？ 見つからなければ None
#   aspect, minor = cam.yolo_axis()            # 長軸 ÷ 短軸 と 短軸の向き（画像の中の角度。手首合わせ）
#   m = cam.precise_measure(hand_dirs)         # 精密計測 → CameraResult（カメラの座標）
#
# 中身は 4 つのファイルに分かれている（呼ぶ側は気にしなくていい）
#   ros_frames.py  撮る（トピックから画像と深度を受け取る）
#   frames.py      画素 → 3 次元の点
#   rgb_detect.py  カラー画像で見つける（YOLO）
#   depth_shape.py 深度で形を測る（皮膚の平面 → 高さマップ → 中心 → プロファイル）
#
# 精密計測（precise_measure）
#   N_MEASURE 回、撮る → 見つける → 形を測る、をして中央値をとる。
#   R・r は短軸のプロファイル 17 点から estimate で出す（強化学習・palpation_planner と同じ計算）。
#   そのとき当てた円の中心で、腫瘍の中心の位置（ゲル指の向き）も直す。
#   結果・画像・深度（npz）・プロファイルの図は LOG_DIR/precise_日時/ に保存する
import os
import json
import time
import warnings
from dataclasses import dataclass
import numpy as np
import cv2

from palpation_perception import config
from palpation_perception import rgb_detect, depth_shape
from hand_sim.circle_fit import fit_upper_part
from hand_sim.observation import estimate, R_RANGE


@dataclass
class CameraResult:
    # precise_measure() の戻り値（カメラの座標。X 画像の右、Y 画像の上、Z カメラ側 [mm]）
    R_mm: float                # 皮膚の平面から腫瘍のてっぺんまでの高さ（estimate）
    r_mm: float                # 球の式に入れる半径（estimate）。記録用（構えは plan() が中央値のプロファイルから出し直す）
    minor_axis_cam_deg: float  # 画像の中の短軸の向き [deg]（YOLO の楕円）。記録用
    aspect: float              # 長軸 ÷ 短軸（YOLO の楕円）。記録用
    center: list               # 腫瘍の中心（皮膚の平面の上）の 3 次元の点 [mm]
    top: list                  # 腫瘍のてっぺんの 3 次元の点 [mm]
    skin_angle_deg: float      # 皮膚の傾き [deg]（0 = D405 に正対）
    profile_u: list            # 十字プロファイル: 短軸（ゲル指の向き）17 点の高さ [mm]（測れない点は nan）
    profile_v: list            # 同じく長軸（指先の向き）23 点

    def to_dict(self):
        out = dict(vars(self))
        out["profile_u"] = nan_to_none(self.profile_u)
        out["profile_v"] = nan_to_none(self.profile_v)
        return out


class Camera:
    def __init__(self, frames):
        # frames: get_frames(n_avg) → (color, depth_m, intr) を持つもの（ROS 版は ros_frames.RosFrames）
        self.model = rgb_detect.load_yolo()
        self.d405 = frames
        self.last_frame = None       # 最後に撮ったフレーム (color, depth_m, intr)。ログ用
        self.last_detection = None   # 最後に見つけた Detection。ログ用

    def find_tumor(self, n_avg=config.N_AVG_APPROACH):
        # 撮って、腫瘍を 1 つ見つける（rgb_detect.Detection）。見つからなければ None
        # カラー映像, 深度画像, カメラ内パラメータを受け取る
        color, depth_m, intr = self.d405.get_frames(n_avg)
        self.last_frame = (color, depth_m, intr)
        self.last_detection = rgb_detect.find_tumor(self.model, color, depth_m, intr)
        return self.last_detection

    def yolo_axis(self):
        # YOLO の楕円を N_MEASURE 回見て、長軸 ÷ 短軸（中央値）と、画像の中の短軸の向き（平均）[度] を返す
        aspects, angles = [], []
        for _ in range(config.N_MEASURE):
            det = self.find_tumor()
            if det is None:
                continue
            aspects.append(rgb_detect.aspect(det.ellipse))
            angles.append(rgb_detect.minor_axis_deg(det.ellipse))
        if not aspects:
            raise RuntimeError("腫瘍が見えません（手首を回すか決められません）")
        return float(np.median(aspects)), rgb_detect.mean_axis_angle(angles)

    def precise_measure(self, hand_dirs, quick=False):
        # N_MEASURE 回測って中央値をとり、CameraResult（カメラの座標）を返す。1 回も測れなければ RuntimeError
        # quick: 1 回だけ測って、画像・数値を保存しない（皮膚の法線を知りたいだけのとき）
        # hand_dirs: ハンドの向き（ゲル指の向き・指先の向き、計測座標）。プロファイルをこの向きで切る（強化学習と同じ向き）
        # 前提: D405 が腫瘍の真上 TARGET_DIST [mm] くらいにある
        log_dir = os.path.join(config.LOG_DIR, "precise_" + time.strftime("%Y%m%d_%H%M%S"))
        if not quick:
            os.makedirs(log_dir, exist_ok=True)

        # 1. 何回か測る
        results = []
        for i in range(1 if quick else config.N_MEASURE):
            res = self.measure_once(hand_dirs)
            if quick:
                if res is not None:
                    results.append(res)
                continue
            color, depth_m, intr = self.last_frame
            cv2.imwrite(os.path.join(log_dir, f"measure_{i}.png"), rgb_detect.draw(color, self.last_detection, intr))
            # 後から解析し直せるように、深度も保存
            np.savez_compressed(os.path.join(log_dir, f"measure_{i}.npz"), color=color, depth_m=depth_m,
                                intr=np.array([intr.fx, intr.fy, intr.ppx, intr.ppy, intr.width, intr.height]))
            if res is None:
                print(f"{i} 回目: 測れませんでした")
                continue
            print_once(i, res)
            save_profile_plot(res, os.path.join(log_dir, f"profile_{i}.png"))
            results.append(res)
        if not results:
            raise RuntimeError("1 回も測れませんでした")

        # 2. 中央値をとる
        def med(key):
            return float(np.median([res[key] for res in results]))

        result = CameraResult(
            R_mm=med("R"), r_mm=med("r"),
            minor_axis_cam_deg=rgb_detect.mean_axis_angle([res["minor_cam"] for res in results]),
            aspect=med("aspect"),
            center=np.median([res["center"] for res in results], axis=0).tolist(),
            top=np.median([res["top"] for res in results], axis=0).tolist(),
            skin_angle_deg=med("skin_angle"),
            profile_u=nanmedian_rows([res["profile_u"] for res in results]),
            profile_v=nanmedian_rows([res["profile_v"] for res in results]))

        # 3. 注意
        if result.skin_angle_deg > config.SKIN_ANGLE_WARN:
            print(f"※ 皮膚が {result.skin_angle_deg:.1f}° 傾いています。R・r の精度が落ちているかもしれません")
        for name, values in [("R", [res["R"] for res in results]), ("r", [res["r"] for res in results])]:
            spread = max(values) - min(values)
            if spread > config.SPREAD_WARN:
                print(f"※ {name} が測るたびに {spread:.2f} mm ばらついています")

        if quick:
            return result
        with open(os.path.join(log_dir, "result.json"), "w", encoding="utf-8") as f:
            json.dump({"result": result.to_dict(),
                       "each": [each_to_dict(res) for res in results]}, f, ensure_ascii=False, indent=2)
        print(f"保存しました: {log_dir}")
        return result

    def measure_once(self, hand_dirs):
        # 1 回測って dict で返す。測れなければ None
        # 十字プロファイルは、ハンドの向き（hand_dirs ＝ hand_axes_camera()）で切る。強化学習の観測と同じ向き
        det = self.find_tumor(config.N_AVG_MEASURE)                   # 撮る・見つける（rgb_detect）
        if det is None:
            return None
        color, depth_m, intr = self.last_frame
        a = depth_shape.analyze(depth_m, intr, det.bbox)               # 形を測る（depth_shape）
        if a is None:
            return None
        pu, pv = depth_shape.cross_profile(a, hand_dirs)
        R, r, _, _ = estimate(pu, pv)                               # 強化学習と同じ計算（短軸 17 点に円）
        fit = fit_upper_part(depth_shape.PROFILE_U, pu)             # estimate の中で当てているのと同じ円
        if fit is not None and not (R_RANGE[0] <= fit["r"] <= R_RANGE[1]):
            fit = None                                              # estimate も円をあきらめて、最大値と幅で出している
        d_min, _ = depth_shape.hand_axes_uv(a, hand_dirs)
        e_gel = d_min[0] * a["e_u"] + d_min[1] * a["e_v"]          # ゲル指側（カメラ座標の 3 次元、皮膚平面の上）
        # 円の中心は輪郭の中心からゲル指側に center_s ずれている → 中心をそこに直す（円が無ければ直さない）
        center = a["center"] + (fit["center_s"] if fit else 0.0) * e_gel
        top = center + R * a["normal"]                              # てっぺん（皮膚の法線方向に R）
        return dict(fit=fit, R=R, r=r, center=center, top=top, profile_u=pu, profile_v=pv,
                    aspect=rgb_detect.aspect(det.ellipse),
                    minor_cam=rgb_detect.minor_axis_deg(det.ellipse),   # 短軸の向き（計測座標）
                    skin_angle=float(np.degrees(np.arccos(a["normal"][2]))))   # 皮膚の法線と光軸のなす角

    def close(self):
        pass


# ============================================================
# ④ の表示・ログ
# ============================================================
def print_once(i, res):
    fit = res["fit"]
    how = f"円 {fit['n_pts']} 点・残差 {fit['rmse']:.2f}" if fit else "円フィット失敗 → 最大値と幅から"
    print(f"{i} 回目: R {res['R']:.2f}  r {res['r']:.2f} mm  （{how}）  皮膚の傾き {res['skin_angle']:.1f}°")


def each_to_dict(res):
    # ログ用に 1 回分の結果をまとめる（円に使った点の配列は除く）
    fit = {k: v for k, v in res["fit"].items() if k not in ("s", "z")} if res["fit"] else None
    return {"R": res["R"], "r": res["r"], "skin_angle_deg": res["skin_angle"], "fit": fit,
            "profile_u": nan_to_none(res["profile_u"]),
            "profile_v": nan_to_none(res["profile_v"])}


def save_profile_plot(res, path):
    # 短軸のプロファイル 17 点と、estimate で当てた円を図にする（点がうまく取れているかの確認用）
    fit = res["fit"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # 日本語用のフォント。入っているものを使う（コンテナは Noto、Windows は BIZ UD。MS Gothic は文字が消えた）
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next((f for f in ("Noto Sans CJK JP", "BIZ UDGothic") if f in have), "DejaVu Sans")
    fig, ax = plt.subplots(figsize=(6, 4))
    if fit:
        t = np.linspace(-np.pi, np.pi, 200)
        ax.plot(fit["center_s"] + fit["r"] * np.cos(t), fit["center_z"] + fit["r"] * np.sin(t),
                c="#2a78d6", label=f"円 r {fit['r']:.2f}  R {fit['R']:.2f}（{fit['n_pts']} 点）")
    ax.plot(depth_shape.PROFILE_U, res["profile_u"], "o", c="#eb6834", ms=4, label="プロファイル 17 点")
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xlim(-18, 18)
    ax.set_ylim(-2, max(res["R"] + 3, 5))
    ax.set_aspect("equal")
    ax.set_xlabel("短軸方向 [mm]")
    ax.set_ylabel("皮膚からの高さ [mm]")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def nan_to_none(values):
    # 測れなかった点（nan）を JSON の null にする
    return [None if not np.isfinite(x) else float(x) for x in values]


def nanmedian_rows(rows):
    # 何回か測ったプロファイルの点ごとの中央値（全部 nan の点は nan のまま。警告は出さない）
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(rows, axis=0).tolist()


def save_log(image, det, name="camera"):
    # ライブ表示の s キー: 画像と数値を logs/ に保存する
    os.makedirs(config.LOG_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(config.LOG_DIR, f"{name}_{stamp}")
    cv2.imwrite(path + ".png", image)
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(det.to_dict() if det else None, f, ensure_ascii=False, indent=2)
    print(f"保存しました: {path}.png / .json")


if __name__ == "__main__":
    # ライブ表示。ライブなので深度の合成は少なめ（n_avg=1）にして速くする
    cam = Camera()
    window = "find_tumor (q: quit, s: save)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            det = cam.find_tumor(n_avg=1)
            color, _, intr = cam.last_frame
            cv2.imshow(window, rgb_detect.draw(color, det, intr))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                det = cam.find_tumor()          # 保存するときは N_AVG_APPROACH フレームで測り直す
                print(det.to_dict() if det else "見つかりませんでした")
                save_log(rgb_detect.draw(cam.last_frame[0], det, cam.last_frame[2]), det)
    finally:
        cam.close()
        cv2.destroyAllWindows()

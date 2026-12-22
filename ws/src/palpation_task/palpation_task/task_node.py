# 司令塔: 卒論の main.py と同じ流れを、MoveIt と tf で動かす
#   探す → カメラを腫瘍の真上 120mm へ → 手首を短軸に合わせる（θ / θ+180° から届く・ぶつからない方）
#   → 精密に測る → 皮膚の傾きに合わせてハンドを傾け、測り直す
#   → つまみ方を計算 → 構える → 指を上げる → 腫瘍の上へ → 皮膚に垂直に下ろす → つまむ → 上げる
#
# 使い方（ターミナル 2 つ）
#   T1: ros2 launch palpation_bringup bringup.launch.py arm:=true robot_ip:=192.168.1.211
#   T2: ros2 run palpation_task task_node
#   最初に、カメラがファントムを 15〜20cm 上から見下ろす位置へ、人がアームを置いておく（Web UI など）
#
# アームなし（arm:=false）
#   T1: ros2 launch palpation_bringup bringup.launch.py
#   T2: ros2 run palpation_task task_node
#   アームの動き（真上へ・手首を合わせる・傾ける・下ろす・上げる）を飛ばし、
#   カメラは今の位置のまま測る。下ろす代わりに、人がファントムを指の間に持っていく（Enter で進む）
#   アームを使うかは、起動時に MoveIt（/compute_cartesian_path）がいるかで自動で決める。
#   はっきり決めたいときは  ros2 run palpation_task task_node --ros-args -p arm:=false
#
# アームの動かし方
#   どの動きも「直線（Cartesian）」で、MoveIt に経路を作らせてから動かす。MoveIt は机（scene_node が置く箱）に
#   ぶつからないか、関節が急に回らないかを確かめる。経路を表示してから Enter で実行（s + Enter で中止）
#   速さは手先 20 mm/s（元の main.py と同じ）
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.srv import GetCartesianPath, GetPositionIK
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from palpation_interfaces.action import Pinch
from palpation_interfaces.srv import FindTumor, LiftFingers, PreciseMeasure, PlanGrasp, SetStance

BASE, EEF = "link_base", "link_eef"
GROUP = "arm"
CAM_DIST = 0.120         # 測るときのカメラ→腫瘍の距離 [m]（元の TARGET_DIST）
CENTER_TOL = 0.0015      # カメラを腫瘍の真上に合わせるときの許容 [m]
STEP_LIMIT = 0.050       # 合わせるときの 1 回の移動の上限 [m]（元の STEP_LIMIT）
SAFE_UP = 0.040          # 横に動くときの余裕の高さ [m]（元の SAFE_UP）
HOVER = 0.040            # 下ろす前に止まる高さ：つまむ位置から皮膚の法線方向にこれだけ上 [m]
SPEED = 0.020            # 手先の速さ [m/s]（元の 20 mm/s）
FINGER_LIFT_DEG = 15.0   # 下りるとき指先が先に当たらないように上げる角度
ROUND_ASPECT = 1.2       # 長軸 ÷ 短軸 がこれ以下なら丸いとみなして手首を回さない
ALIGN_TOL_DEG = 3.0      # 手首のずれがこれ以下なら回さない
TABLE_TOP_Z = -0.001     # 机の上面（config/scene.yaml と同じ）
TABLE_MARGIN = 0.010     # ゲルの面が机の上面からこれより下になる目標は断る
GEL_R = 0.0172           # ロール軸 → ゲルの面 [m]（URDF の gel_center と同じ）
TILT_TOL_DEG = 3.0       # 皮膚の傾きがこれ以下ならハンドを傾けない
MAX_TILT_DEG = 50.0      # これより傾いた皮膚には合わせない（止める）
PRESS_GAP = 0.001        # 1本で押すとき：ゲル中心を腫瘍のてっぺんからこれだけ上（皮膚の法線方向）に置く [m]
ARM_WAIT_SEC = 3.0       # arm:=auto のとき、MoveIt を探す時間
NO_ARM_GEL_SIDE = (1.0, 0.0, 0.0)   # アームなしのときのハンドの向き（カメラの光学座標で固定。tf を使わない）
NO_ARM_FINGERTIP = (0.0, 1.0, 0.0)
JUMP_RAD = 0.35          # 経路の隣どうしの点で、関節がこれ以上回っていたら「急に回る経路」として断る


# ---------- 行列の小道具（4x4 の同次変換） ----------
def q2m(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def m2q(R):
    # 回転行列 → クォータニオン (x, y, z, w)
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


def rotz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def to_pose(M):
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in M[:3, 3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in m2q(M[:3, :3]))
    return p


def wrap_axis(deg):
    # 軸の向きの差を -90〜90° にする（180° 回すと同じ軸なので）
    return (deg + 90.0) % 180.0 - 90.0


def rot_between(a, b):
    # ベクトル a を b に重ねる、いちばん小さい回転（ロドリゲスの式）
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    k = np.cross(a, b)
    s, c = np.linalg.norm(k), float(np.dot(a, b))
    if s < 1e-9:
        return np.eye(3)
    k /= s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def heading(v):
    return math.degrees(math.atan2(v[1], v[0]))


class Task(Node):
    def __init__(self):
        super().__init__("palpation_task")
        mode = str(self.declare_parameter("arm", "auto").value).lower()   # auto / true / false
        self.use_rl = bool(self.declare_parameter("rl", True).value)     # 強化学習の補正を使うか（-p rl:=false で球の式だけ）
        self.cli_find = self.create_client(FindTumor, "/find_tumor")
        self.cli_measure = self.create_client(PreciseMeasure, "/precise_measure")
        self.cli_plan = self.create_client(PlanGrasp, "/plan_grasp")
        self.cli_stance = self.create_client(SetStance, "/hand/set_stance")
        self.cli_lift = self.create_client(LiftFingers, "/hand/lift_fingers")
        self.act_pinch = ActionClient(self, Pinch, "/hand/pinch")
        self.cli_cart = self.create_client(GetCartesianPath, "/compute_cartesian_path")   # MoveIt：直線の経路
        self.cli_ik = self.create_client(GetPositionIK, "/compute_ik")                    # MoveIt：逆運動学
        self.act_exec = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")      # MoveIt：経路を実行

        # アームを使うか：auto なら MoveIt がいるかで決める
        if mode == "auto":
            self.arm = self.cli_cart.wait_for_service(timeout_sec=ARM_WAIT_SEC)
        else:
            self.arm = mode in ("true", "1", "yes")
        self.get_logger().info(f"アーム: {'使う' if self.arm else '使わない'}（arm:={mode}）")
        self.get_logger().info(f"強化学習の補正: {'あり' if self.use_rl else 'なし（球の式だけ）'}（rl:={str(self.use_rl).lower()}）")

        clis = [self.cli_find, self.cli_measure, self.cli_plan, self.cli_stance, self.cli_lift]
        acts = [(self.act_pinch, "/hand/pinch")]
        if self.arm:
            clis += [self.cli_cart, self.cli_ik]
            acts += [(self.act_exec, "/execute_trajectory")]
        for cli in clis:
            while not cli.wait_for_service(timeout_sec=1.0):
                self.get_logger().info(f"{cli.srv_name} を待っています…")
        for act, name in acts:
            while not act.wait_for_server(timeout_sec=1.0):
                self.get_logger().info(f"{name} を待っています…")

        if self.arm:
            # tf は別のノードで受け続ける（メインのほうはサービスの返事を待って止まることがあるので）
            self.tf_node = rclpy.create_node("palpation_task_tf")
            self.tf = Buffer()
            self.tf_listener = TransformListener(self.tf, self.tf_node)
            ex = SingleThreadedExecutor()
            ex.add_node(self.tf_node)
            threading.Thread(target=ex.spin, daemon=True).start()
            while not self.tf.can_transform(BASE, "gel_center", Time(), Duration(seconds=1.0)):
                self.get_logger().info("tf（link_base → gel_center）を待っています…")
        self.get_logger().info("全部つながりました")

    # ---------- 呼び出しの小道具 ----------
    def call(self, client, req):
        future = client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def run_action(self, client, goal, feedback=None):
        gf = client.send_goal_async(goal, feedback_callback=feedback)
        rclpy.spin_until_future_complete(self, gf)
        handle = gf.result()
        if not handle.accepted:
            return None
        rf = handle.get_result_async()
        rclpy.spin_until_future_complete(self, rf)
        return rf.result().result

    def mat(self, target, source):
        # source の座標系が target の座標系から見てどこにあるか（4x4）
        t = self.tf.lookup_transform(target, source, Time(), Duration(seconds=1.0)).transform
        M = np.eye(4)
        M[:3, :3] = q2m(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w)
        M[:3, 3] = (t.translation.x, t.translation.y, t.translation.z)
        return M

    def point_in_base(self, frame, p):
        return (self.mat(BASE, frame) @ np.array([p.x, p.y, p.z, 1.0]))[:3]

    def stance(self, slide, slide_pad, roll):
        req = SetStance.Request()
        req.slide, req.slide_pad, req.roll = float(slide), float(slide_pad), float(roll)
        return self.call(self.cli_stance, req)

    # ---------- アームを直線で動かす ----------
    def cartesian(self, waypoints):
        # MoveIt に直線の経路を作ってもらう（机とぶつかる・届かないところで止まる → fraction < 1）
        req = GetCartesianPath.Request()
        req.header.frame_id = BASE
        req.start_state.is_diff = True          # 今のアームの状態から
        req.group_name = GROUP
        req.link_name = EEF
        req.waypoints = [to_pose(M) for M in waypoints]
        req.max_step = 0.005                    # 5mm ごとに逆運動学を解く
        req.jump_threshold = 0.0                # 関節の飛びは下で自分で調べる
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = 0.1
        req.max_acceleration_scaling_factor = 0.1
        if hasattr(req, "max_cartesian_speed"):  # 手先の速さの上限
            req.cartesian_speed_limited_link = EEF
            req.max_cartesian_speed = SPEED
        res = self.call(self.cli_cart, req)
        traj = res.solution.joint_trajectory
        # 関節が急に回る（ぐるっと回ってケーブルを引っ張る）経路でないか
        q = np.array([pt.positions for pt in traj.points]) if traj.points else np.zeros((0, 7))
        jump = float(np.abs(np.diff(q, axis=0)).max()) if len(q) > 1 else 0.0
        travel = np.degrees(q[-1] - q[0]) if len(q) > 1 else np.zeros(7)
        return res, res.fraction, jump, travel, traj.joint_names

    def move(self, waypoints, label, confirm=True):
        res, frac, jump, travel, names = self.cartesian(waypoints)
        E = self.mat(BASE, EEF)
        end = waypoints[-1][:3, 3]
        self.get_logger().info(
            f"【{label}】手先 ({E[0, 3] * 1000:.0f}, {E[1, 3] * 1000:.0f}, {E[2, 3] * 1000:.0f}) → "
            f"({end[0] * 1000:.0f}, {end[1] * 1000:.0f}, {end[2] * 1000:.0f}) mm")
        if frac < 0.999:
            self.get_logger().error(f"   経路が {frac * 100:.0f}% までしか作れません（机にぶつかる・届かない）。止めます")
            return False
        if jump > JUMP_RAD:
            self.get_logger().error(f"   途中で関節が {math.degrees(jump):.0f}° 飛ぶ経路です。止めます")
            return False
        moved = ", ".join(f"{n} {d:+.0f}°" for n, d in zip(names, travel) if abs(d) >= 1.0)
        self.get_logger().info(f"   関節の回る量  {moved or 'ほぼなし'}")
        if confirm and input("   rviz で確認して Enter で動かす（s + Enter で中止）> ").strip() == "s":
            return False
        r = self.run_action(self.act_exec, ExecuteTrajectory.Goal(trajectory=res.solution))
        if r is None or r.error_code.val != 1:
            self.get_logger().error(f"   実行に失敗しました（{None if r is None else r.error_code.val}）")
            return False
        return True

    def ik_ok(self, M):
        # その手先の姿勢に、机にぶつからずに届くか（MoveIt の逆運動学）
        req = GetPositionIK.Request()
        req.ik_request.group_name = GROUP
        req.ik_request.robot_state.is_diff = True
        req.ik_request.avoid_collisions = True
        req.ik_request.ik_link_name = EEF
        req.ik_request.pose_stamped.header.frame_id = BASE
        req.ik_request.pose_stamped.pose = to_pose(M)
        req.ik_request.timeout = Duration(seconds=0.2).to_msg()
        return self.call(self.cli_ik, req).error_code.val == 1

    # ---------- つかむときの手先の目標 ----------
    def hand_point(self):
        # ハンドの「つまむ基準点」：ハンドの中心線（x=0）上、ゲルの面の中心と同じ指の長さの位置、高さはロール軸
        #   今の指の構え（slide・roll）を tf から読む → link_eef から見た位置を返す
        Hg = self.mat("hand_base", "gel_center")
        Hb = self.mat("hand_base", "gel_base")
        p_hand = np.array([0.0, Hg[1, 3], Hb[2, 3], 1.0])
        return (self.mat(EEF, "hand_base") @ p_hand)[:3]

    def grasp_eef(self, R_eef, tumor, normal, forward_mm, lateral_mm, height_mm):
        # 手首の向き R_eef のとき、基準点を「腫瘍 ＋ forward（指先側）＋ lateral（ゲル指側）＋ height（皮膚の法線方向）」
        # に置く手先の姿勢（元の plan() と同じ決まり。元は皮膚が水平の前提で、法線＝真上だった）
        #   tumor : 皮膚平面上の腫瘍中心、normal : 皮膚の法線（外向き、単位ベクトル）
        R_hand = R_eef @ self.mat(EEF, "hand_base")[:3, :3]
        e_gel = R_hand[:, 0] - np.dot(R_hand[:, 0], normal) * normal    # 皮膚の面に沿った向きにする
        e_tip = -R_hand[:, 1] + np.dot(R_hand[:, 1], normal) * normal
        e_gel /= np.linalg.norm(e_gel)
        e_tip /= np.linalg.norm(e_tip)
        goal = tumor + (forward_mm * e_tip + lateral_mm * e_gel + height_mm * normal) / 1000
        M = np.eye(4)
        M[:3, :3] = R_eef
        M[:3, 3] = goal - R_eef @ self.hand_point()
        return M, goal

    # ---------- ① 探して、カメラを腫瘍の真上 120mm へ ----------
    def find(self):
        return self.call(self.cli_find, FindTumor.Request()).detection

    def approach(self, first_confirm=True):
        for i in range(6):
            for _ in range(3):                    # 見つからなければ 3 回までやり直す
                d = self.find()
                if d.found:
                    break
            if not d.found:
                self.get_logger().error("腫瘍が見つかりません（YOLO が見つけていないか、深度がおかしい。"
                                        "/debug_image と T1 のログを見てください）")
                return None
            tumor = self.point_in_base(d.header.frame_id, d.center)
            O = self.mat(BASE, d.header.frame_id)
            aim = (O @ np.array([0.0, 0.0, CAM_DIST, 1.0]))[:3]   # カメラの真正面 120mm の点
            delta = tumor - aim
            err = float(np.linalg.norm(delta))
            self.get_logger().info(f"① 腫瘍まで {d.center.z * 1000:.0f} mm、"
                                   f"真上 120mm からのずれ {err * 1000:.1f} mm")
            if err < CENTER_TOL:
                return d
            if err > STEP_LIMIT:
                delta *= STEP_LIMIT / err
            M = self.mat(BASE, EEF)
            M[:3, 3] += delta
            if not self.move([M], f"カメラを腫瘍の真上へ（{i + 1} 回目）", confirm=(first_confirm and i == 0)):
                return None
        return self.find()

    # ---------- 手首を短軸に合わせる：θ と θ+180° から選ぶ ----------
    def align_wrist(self, d):
        if d.aspect <= ROUND_ASPECT:
            self.get_logger().info(f"   ほぼ丸い（長/短 {d.aspect:.2f}）ので手首は回しません")
            return d
        O = self.mat(BASE, d.header.frame_id)
        a = math.radians(d.minor_axis_deg)          # 計測座標（X 右・Y 上）の向き → 光学座標（y 下）
        minor = O[:3, :3] @ np.array([math.cos(a), -math.sin(a), 0.0])
        e_gel = self.mat(BASE, "hand_base")[:3, 0]
        d0 = wrap_axis(heading(minor) - heading(e_gel))
        if abs(d0) <= ALIGN_TOL_DEG:
            self.get_logger().info(f"   手首のずれ {d0:+.1f}° なので回しません")
            return d
        tumor = self.point_in_base(d.header.frame_id, d.center)
        E = self.mat(BASE, EEF)
        cam = O[:3, 3]
        best = None
        for deg in (d0, d0 - 180.0 if d0 > 0 else d0 + 180.0):
            # (1) 40mm 上げて、カメラの位置を中心に手首を deg 回す経路
            up = E.copy()
            up[2, 3] += SAFE_UP
            R = rotz(deg)
            rot = np.eye(4)
            rot[:3, :3] = R @ E[:3, :3]
            rot[:3, 3] = cam + [0, 0, SAFE_UP] + R @ (E[:3, 3] - cam)
            _, frac, jump, travel, _ = self.cartesian([up, rot])
            # (2) その向きのまま、腫瘍をつまむ姿勢（の 5cm 上）に届くか（まだ測っていないので仮の高さ）
            G, _ = self.grasp_eef(rot[:3, :3], tumor, np.array([0.0, 0.0, 1.0]), 0.0, 0.0, 29.0)
            G[2, 3] += 0.05
            reach = self.ik_ok(G)
            ok = frac >= 0.999 and jump <= JUMP_RAD and reach
            cost = float(np.abs(travel).sum())
            self.get_logger().info(f"   候補 {deg:+.1f}°：回す経路 {frac * 100:.0f}%、つまむ位置に"
                                   f"{'届く' if reach else '届かない/ぶつかる'}、関節の回る量 計{cost:.0f}° → "
                                   f"{'OK' if ok else 'NG'}")
            if ok and (best is None or cost < best[0]):
                best = (cost, deg, up, rot)
        if best is None:
            self.get_logger().error("どちらの向きでも届かない（またはぶつかる）ので止めます")
            return None
        self.get_logger().info(f"   手首を {best[1]:+.1f}° 回します")
        if not self.move([best[2], best[3]], "手首を回す"):
            return None
        return self.approach(first_confirm=False)

    # ---------- ② 精密に測る ----------
    def measure(self, frame, quick=False):
        # ハンドの向きは tf から、カメラの光学座標で渡す。quick: 1 回だけ測る（皮膚の法線を知るためだけ）
        #   アームなしのときは tf を使わず、固定の向きを渡し、計測の結果だけ返す
        req = PreciseMeasure.Request()
        req.quick = quick
        if self.arm:
            O = self.mat(frame, "hand_base")
            gel_side, fingertip = O[:3, 0], -O[:3, 1]
        else:
            gel_side, fingertip = NO_ARM_GEL_SIDE, NO_ARM_FINGERTIP
        req.gel_side_dir.x, req.gel_side_dir.y, req.gel_side_dir.z = (float(v) for v in gel_side)
        req.fingertip_dir.x, req.fingertip_dir.y, req.fingertip_dir.z = (float(v) for v in fingertip)
        m = self.call(self.cli_measure, req)
        if not m.success:
            self.get_logger().error(f"② 計測に失敗: {m.message}")
            return None, None, None
        self.get_logger().info(f"② {'（法線だけ）' if quick else ''}{m.message}")
        if not self.arm:
            return m, None, None
        center = self.point_in_base(m.center.header.frame_id, m.center.point)   # 皮膚平面上の腫瘍中心
        top = self.point_in_base(m.top.header.frame_id, m.top.point)            # てっぺん ＝ 中心 ＋ R × 皮膚の法線
        normal = top - center
        if np.linalg.norm(normal) < 1e-4:
            self.get_logger().error("② 皮膚の法線が求まりません（R がほぼ 0）")
            return None, None, None
        normal /= np.linalg.norm(normal)
        cam_axis = self.mat(BASE, frame)[:3, 2]
        if np.dot(normal, cam_axis) > 0:          # 法線はカメラの方（皮膚の外）を向くようにそろえる
            normal = -normal
        return m, center, normal

    # ---------- 皮膚の傾きに合わせてハンドを傾ける ----------
    def tilt_to_skin(self, d, tumor, normal):
        # ハンドの甲の向き（hand_base の +z）を皮膚の法線に重ねる。腫瘍を中心に回すので、カメラは腫瘍を見たまま
        E = self.mat(BASE, EEF)
        up = self.mat(BASE, "hand_base")[:3, 2]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(up, normal))))))
        if ang <= TILT_TOL_DEG:
            self.get_logger().info(f"   皮膚とハンドのずれ {ang:.1f}° なので傾けません")
            return d
        if ang > MAX_TILT_DEG:
            self.get_logger().error(f"皮膚が {ang:.0f}° 傾いています（上限 {MAX_TILT_DEG:.0f}°）。止めます")
            return None
        R = rot_between(up, normal)
        cam_axis = self.mat(BASE, d.header.frame_id)[:3, 2]          # カメラの光軸（腫瘍へ向かう向き）
        back = E.copy()
        back[:3, 3] -= SAFE_UP * cam_axis                            # まず光軸に沿って 40mm 下がる（離れる）
        tilt = np.eye(4)
        tilt[:3, :3] = R @ E[:3, :3]
        tilt[:3, 3] = tumor + R @ (back[:3, 3] - tumor)              # 腫瘍を中心に回す
        self.get_logger().info(f"   皮膚に合わせてハンドを {ang:.1f}° 傾けます")
        if not self.move([back, tilt], "皮膚に合わせて傾ける"):
            return None
        return self.approach(first_confirm=False)

    # ---------- ③〜⑤ 計算して構え、指を上げる（アームあり・なし共通） ----------
    def plan_and_set(self, m):
        req = PlanGrasp.Request()
        req.profile_u, req.profile_v, req.use_policy = m.profile_u, m.profile_v, self.use_rl
        p = self.call(self.cli_plan, req)
        if not p.success:
            self.get_logger().error(f"③ 計算に失敗: {p.message}")
            return None
        self.get_logger().info(f"③ 指{p.fingers}本、slide {p.slide:.1f} / {p.slide_pad:.1f} mm、roll {p.roll:.1f}°、"
                               f"forward {p.forward:+.1f}、lateral {p.lateral:+.1f}、height {p.height:.1f} mm")
        s = self.stance(p.slide, p.slide_pad, p.roll)
        if not s.success:
            self.get_logger().error(f"④ 構えに失敗: {s.message}")
            return None
        self.get_logger().info("④ 構えました")
        return p

    def lift_fingers(self):
        # ⑤ 指を上げる（下りるとき指先が先に皮膚に当たらないように）
        req = LiftFingers.Request()
        req.deg = FINGER_LIFT_DEG
        r = self.call(self.cli_lift, req)
        if not r.success:
            self.get_logger().error(f"⑤ 指を上げられません: {r.message}")
            return False
        self.get_logger().info("⑤ 指を上げました")
        return True

    def pinch(self, press):
        # ⑥ つまむ → 保持 → 離す。1本のときはゲル指だけ（パッド指は下げない）
        r = self.run_action(self.act_pinch, Pinch.Goal(gel_only=press),
                            lambda fb: self.get_logger().info(f"   つまみ中: {fb.feedback.phase}"))
        ok = r is not None and r.success
        self.get_logger().info(f"⑥ つまむ: {'成功' if ok else '失敗'} {'' if r is None else r.message}")
        return ok

    # ---------- 全体の流れ（アームなし） ----------
    def run_no_arm(self):
        self.stance(5, 5, 0)
        for _ in range(3):                    # 見つからなければ 3 回までやり直す
            d = self.find()
            if d.found:
                break
        if not d.found:
            self.get_logger().error("腫瘍が見つかりません。終わります")
            return False
        self.get_logger().info(f"① 見つけました（自信度 {d.confidence:.2f}、長/短 {d.aspect:.2f}）")
        m, _, _ = self.measure(d.header.frame_id)
        if m is None:
            return False
        p = self.plan_and_set(m)
        if p is None:
            return False
        press = p.fingers == 1
        if not press and not self.lift_fingers():
            return False
        # アームの 上げる → 腫瘍の上へ → 下ろす の代わりに、人がファントムを持っていく
        input("ファントムの腫瘍を、ゲル指とパッド指の間に持ってきて Enter（つまみます）")
        ok = self.pinch(press)
        self.stance(5, 5, 0)
        self.get_logger().info("終わりました")
        return ok

    # ---------- 全体の流れ（アームあり） ----------
    def run(self):
        if not self.arm:
            return self.run_no_arm()
        input("カメラがファントムを 15〜20cm 上から見下ろす位置にアームを置いたら Enter")
        self.stance(5, 5, 0)

        # ① 探す → カメラを真上 120mm へ → 手首を合わせる
        d = self.approach()
        if d is None:
            return False
        d = self.align_wrist(d)
        if d is None:
            return False
        self.get_logger().info(f"① 見つけました（自信度 {d.confidence:.2f}、長/短 {d.aspect:.2f}）")

        # ② まず 1 回だけ測って皮膚の法線を知る → 傾いていたらハンドを合わせる → 正対して精密に測る（③はこの値で計算）
        m, tumor, normal = self.measure(d.header.frame_id, quick=True)
        if m is None:
            return False
        self.get_logger().info(f"   皮膚の法線 ({normal[0]:+.2f}, {normal[1]:+.2f}, {normal[2]:+.2f})")
        d2 = self.tilt_to_skin(d, tumor, normal)
        if d2 is None:
            return False
        m, tumor, normal = self.measure(d2.header.frame_id)
        if m is None:
            return False

        # ③ つまみ方を計算する → ④ 構える（このあと tf の指の位置が構えた形になる）
        p = self.plan_and_set(m)
        if p is None:
            return False
        time.sleep(1.0)                        # 指が動き終わって tf に反映されるのを待つ
        E = self.mat(BASE, EEF)
        press = p.fingers == 1
        if press:
            # 1本で押す：式の θ・前後・横は使わず、ゲル中心（tf の gel_center）を腫瘍のてっぺんの真上 PRESS_GAP に置く
            #   calib_hand で測った「ゲル中心がてっぺんに触れる位置」と同じ考え。押すのはこのあとハンドの関節で
            top = tumor + m.big_r_mm / 1000 * normal
            gel = self.mat(EEF, "gel_center")[:3, 3]
            G = E.copy()
            G[:3, 3] = top + PRESS_GAP * normal - E[:3, :3] @ gel
            goal = top + PRESS_GAP * normal + GEL_R * normal     # 下の「ゲルの面の高さ」の表示を、2本のときとそろえる
        else:
            G, goal = self.grasp_eef(E[:3, :3], tumor, normal, p.forward, p.lateral, p.height)
        gel_z = (goal - GEL_R * normal)[2]
        self.get_logger().info(f"④ 構えました。つまむ位置の手先 ({G[0, 3] * 1000:.0f}, {G[1, 3] * 1000:.0f}, "
                               f"{G[2, 3] * 1000:.0f}) mm、ゲルの面の高さ {gel_z * 1000:.0f} mm（机の上面 {TABLE_TOP_Z * 1000:.0f}）")
        if gel_z < TABLE_TOP_Z + TABLE_MARGIN:
            self.get_logger().error("ゲルの面が机に近すぎる目標です。止めます")
            return False

        # ⑤ 指を上げる（下りるとき指先が先に皮膚に当たらないように）
        #   1本で押すときは上げない（上げるとゲル中心がてっぺんの真上からずれる。まっすぐ下ろせばゲルが一番下）
        if not press and not self.lift_fingers():
            return False

        # 腫瘍の上へ：皮膚から離れる → 皮膚に平行に動く → つまむ位置の 40mm 上まで下りて止まる → 皮膚に垂直に下ろす
        #   元の main.py（上げる → 横へ → 下ろす）を、「上」＝皮膚の法線にしたもの。横に動く高さ = max(今, 目標) + 40mm
        #   横に動く高さは、測った姿勢（カメラが 120mm 上）から決まるので高い。そこで一度止まらず、HOVER まで下りてから止まる
        h_now = float(np.dot(E[:3, 3] - tumor, normal))
        h_goal = float(np.dot(G[:3, 3] - tumor, normal))
        h_safe = max(h_now, h_goal) + SAFE_UP
        up = E.copy()
        up[:3, 3] += (h_safe - h_now) * normal
        above = G.copy()
        above[:3, 3] += (h_safe - h_goal) * normal
        hover = G.copy()
        hover[:3, 3] += HOVER * normal
        if not self.move([up, above, hover], "腫瘍の上へ（40mm 上で止まる）"):
            return False
        if not self.move([G], "てっぺんの真上まで下ろす" if press else "皮膚に垂直に下ろす"):
            return False

        # ⑥ つまむ → 保持 → 離す
        ok = self.pinch(press)

        # 上げて、指をまっすぐに戻す
        self.move([above], "上げる", confirm=False)
        self.stance(5, 5, 0)
        self.get_logger().info("終わりました")
        return ok


def main():
    rclpy.init()
    node = Task()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

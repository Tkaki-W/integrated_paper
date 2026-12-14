# 司令塔（アームなし版）: 探す → 精密に測る → つまみ方を計算 → ハンドを構える → 指を上げる → つまむ
#   アームの動き（上げる・腫瘍の上へ・下ろす）の代わりに、人がファントムを持っていく（Enter で進む）
#   使い方: ros2 launch palpation_bringup bringup.launch.py を起動してから  ros2 run palpation_task task_node
#   （Enter で進めるので launch には入れず、別のターミナルで動かす）
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from palpation_interfaces.action import Pinch
from palpation_interfaces.srv import FindTumor, LiftFingers, PreciseMeasure, PlanGrasp, SetStance

FINGER_LIFT_DEG = 15.0   # 下りるとき指先が先に当たらないように上げる角度


class Task(Node):
    def __init__(self):
        super().__init__("palpation_task")
        self.cli_find = self.create_client(FindTumor, "/find_tumor")
        self.cli_measure = self.create_client(PreciseMeasure, "/precise_measure")
        self.cli_plan = self.create_client(PlanGrasp, "/plan_grasp")
        self.cli_stance = self.create_client(SetStance, "/hand/set_stance")
        self.cli_lift = self.create_client(LiftFingers, "/hand/lift_fingers")
        self.act_pinch = ActionClient(self, Pinch, "/hand/pinch")   # 時間がかかる仕事はアクション
        # 相手のノードが全部起動するまで待つ（1つでも欠けると、呼んだところで止まってしまうため）
        for cli in (self.cli_find, self.cli_measure, self.cli_plan, self.cli_stance, self.cli_lift):
            while not cli.wait_for_service(timeout_sec=1.0):
                self.get_logger().info(f"{cli.srv_name} を待っています…")
        while not self.act_pinch.wait_for_server(timeout_sec=1.0):
            self.get_logger().info("/hand/pinch を待っています…")
        self.get_logger().info("全部つながりました")

    def call(self, client, req):
        # サービスを1回呼んで、返事を返す（頼む → 待つ → 受け取る）
        future = client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def pinch(self):
        # アクションを1回実行する。サービスと違い「受け付けた」「途中経過」「結果」の3段階で返ってくる
        goal_future = self.act_pinch.send_goal_async(
            Pinch.Goal(), feedback_callback=lambda fb: self.get_logger().info(
                f"   つまみ中: {fb.feedback.phase}"))
        rclpy.spin_until_future_complete(self, goal_future)
        handle = goal_future.result()
        if not handle.accepted:
            return False, "受け付けられませんでした"
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        r = result_future.result().result
        return r.success, r.message

    def run(self):
        # ① 探す
        req = FindTumor.Request()
        d = self.call(self.cli_find, req).detection
        if not d.found:
            self.get_logger().info("腫瘍が見つかりません。終わります")
            return False
        self.get_logger().info(f"① 見つけました（自信度 {d.confidence:.2f}）")

        # ② 精密に測る
        #   ハンドの向き（カメラの光学座標）。アームなし版なので固定の値。アームを入れたら tf から出す
        req = PreciseMeasure.Request()
        req.gel_side_dir.x = 1.0      # ゲル指の方向
        req.fingertip_dir.y = 1.0     # 指先の方向
        m = self.call(self.cli_measure, req)
        if not m.success:
            self.get_logger().info(f"② 計測に失敗: {m.message}")
            return False
        self.get_logger().info(f"② {m.message}")

        # ③ つまみ方を計算する
        req = PlanGrasp.Request()
        req.profile_u = m.profile_u
        req.profile_v = m.profile_v
        req.use_policy = True
        p = self.call(self.cli_plan, req)
        if not p.success:
            self.get_logger().info(f"③ 計算に失敗: {p.message}")
            return False
        self.get_logger().info(f"③ 指{p.fingers}本、slide {p.slide:.1f} / {p.slide_pad:.1f} mm、roll {p.roll:.1f}°")

        # ④ ハンドを構える
        req = SetStance.Request()
        req.slide = p.slide
        req.slide_pad = p.slide_pad
        req.roll = p.roll
        s = self.call(self.cli_stance, req)
        if not s.success:
            self.get_logger().info(f"④ 構えに失敗: {s.message}")
            return False
        self.get_logger().info("④ 構えました")

        # ⑤ 指を上げる（下りるとき指先が先に皮膚に当たらないように）
        req = LiftFingers.Request()
        req.deg = FINGER_LIFT_DEG
        r = self.call(self.cli_lift, req)
        if not r.success:
            self.get_logger().info(f"⑤ 指を上げられません: {r.message}")
            return False
        self.get_logger().info("⑤ 指を上げました")

        # アームなし版：アームの 上げる → 腫瘍の上へ → 下ろす の代わりに、人がファントムを持っていく
        input("ファントムの腫瘍を、ゲル指とパッド指の間に持ってきて Enter（つまみます）")

        # ⑥ つまむ → 保持 → 離す
        ok, msg = self.pinch()
        self.get_logger().info(f"⑥ つまむ: {'成功' if ok else '失敗'} {msg}")

        # 指をまっすぐに戻す
        req = SetStance.Request()
        req.slide, req.slide_pad, req.roll = 5.0, 5.0, 0.0
        self.call(self.cli_stance, req)
        self.get_logger().info("終わりました")
        return ok


def main():
    rclpy.init()
    node = Task()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

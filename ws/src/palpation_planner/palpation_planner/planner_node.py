# 構えの計算ノード
#   サービス plan_grasp (palpation_interfaces/srv/PlanGrasp)
#     プロファイル（短軸 17 点・長軸 23 点）→ 何本で触るか・スライド・ロール・ハンドの置き方
#   計算だけで、何も動かさない。結果は log_dir に plan_日時.json で残す
import json
import math
import os
import time
from dataclasses import asdict

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node

from palpation_interfaces.srv import PlanGrasp
from palpation_planner.core import Planner


class PlannerNode(Node):
    def __init__(self):
        super().__init__("grasp_planner")
        share = get_package_share_directory("palpation_planner")
        p2 = self.declare_parameter("policy_2fingers", os.path.join(share, "models", "run11.zip")).value
        p1 = self.declare_parameter("policy_1finger", "").value
        self.log_dir = self.declare_parameter("log_dir", os.path.expanduser("~/.ros/palpation_logs")).value
        self.planner = Planner({2: p2, 1: p1})
        self.create_service(PlanGrasp, "plan_grasp", self.on_plan)
        self.get_logger().info(f"構えの計算の準備ができました（2本: {os.path.basename(p2) or 'なし'}、1本: {os.path.basename(p1) or 'なし'}）")

    def on_plan(self, req, res):
        # ROS の float64[] は NaN を送れるので、測れない点は NaN のまま来る
        try:
            g = self.planner.plan(list(req.profile_u), list(req.profile_v), req.use_policy)
        except Exception as e:      # 形が式に合わない・方策が読めないなど
            res.success, res.message = False, str(e)
            self.get_logger().warn(res.message)
            return res
        res.success = True
        res.fingers, res.slide, res.slide_pad, res.roll = g.fingers, g.slide, g.slide_pad, g.roll
        res.forward, res.lateral, res.height = g.forward, g.lateral, g.height
        how = "でつまむ" if g.fingers == 2 else "で押す"
        res.message = f"R {g.R:.2f} r {g.r:.2f} → {g.fingers}本{how}"
        self.get_logger().info(
            f"{res.message}  スライド {g.slide:.1f}/{g.slide_pad:.1f} mm  ロール {g.roll:.1f}°  "
            f"補正 {', '.join(f'{v:+.2f}' for v in g.act)}")
        self.save(req, g)
        return res

    def save(self, req, g):
        os.makedirs(self.log_dir, exist_ok=True)
        clean = lambda xs: [None if not math.isfinite(v) else v for v in xs]
        path = os.path.join(self.log_dir, "plan_" + time.strftime("%Y%m%d_%H%M%S") + ".json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"use_rl": req.use_policy, "profile_u": clean(req.profile_u), "profile_v": clean(req.profile_v),
                       "grasp": asdict(g)}, f, ensure_ascii=False, indent=2)


def main():
    rclpy.init()
    rclpy.spin(PlannerNode())
    rclpy.shutdown()

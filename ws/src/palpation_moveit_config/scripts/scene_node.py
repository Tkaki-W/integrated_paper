#!/usr/bin/env python3
"""机と腕ファントムを MoveIt の「ぶつかってはいけない物」として置く（1 回置いたら終わる）

  moveit.launch.py から自動で起動する。値は config/scene.yaml
  use_phantom: false のときは机だけ（腕は点群の Octomap で見る）
  形は近似：机＝箱、腕＝円柱、トレイ＝箱（腕のてっぺんから 21mm 埋まる）、受け台＝両側の板
"""
import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, ObjectColor, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive

FRAME = "link_base"


def quat(axis, deg):
    # 軸まわりに deg 度回す回転（クォータニオン x, y, z, w）
    h = math.radians(deg) / 2
    return (axis[0] * math.sin(h), axis[1] * math.sin(h), axis[2] * math.sin(h), math.cos(h))


def qmul(a, b):
    # 回転をつなぐ（a のあとに、a から見た b）
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def rotate(q, v):
    # ベクトル v を q で回す
    x, y, z, _ = qmul(qmul(q, (v[0], v[1], v[2], 0.0)), (-q[0], -q[1], -q[2], q[3]))
    return (x, y, z)


def pose(p, q):
    m = Pose()
    m.position.x, m.position.y, m.position.z = p
    m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w = q
    return m


def obj(name, kind, dims, p, q):
    o = CollisionObject()
    o.id = name
    o.header.frame_id = FRAME
    o.operation = CollisionObject.ADD
    o.primitives.append(SolidPrimitive(type=kind, dimensions=list(dims)))
    o.primitive_poses.append(pose(p, q))
    return o


def color(name, r, g, b, a=1.0):
    c = ObjectColor(id=name)
    c.color.r, c.color.g, c.color.b, c.color.a = r, g, b, a
    return c


class Scene(Node):
    def __init__(self):
        super().__init__("scene")
        for name, default in [("table_size", [1.0, 1.0, 0.02]), ("table_center", [0.3, 0.0, -0.011]),
                              ("use_phantom", False), ("phantom_center", [0.45, 0.0, 0.06]), ("phantom_yaw_deg", 0.0),
                              ("phantom_roll_deg", 0.0), ("phantom_radius", 0.04), ("phantom_length", 0.10)]:
            self.declare_parameter(name, default)
        self.cli = self.create_client(ApplyPlanningScene, "/apply_planning_scene")

    def build(self):
        g = lambda n: self.get_parameter(n).value
        c, r, length = g("phantom_center"), g("phantom_radius"), g("phantom_length")
        # 腕の座標：y＝腕の軸、z＝トレイの向き。机の上で yaw だけ回した向き（q_base）と、さらに軸まわりに roll（q_arm）
        q_base = quat((0, 0, 1), g("phantom_yaw_deg"))
        q_arm = qmul(q_base, quat((0, 1, 0), g("phantom_roll_deg")))
        at = lambda q, v: tuple(c[i] + rotate(q, v)[i] for i in range(3))   # 腕の座標 v → 台座の座標

        objs = [obj("table", SolidPrimitive.BOX, g("table_size"), g("table_center"), (0.0, 0.0, 0.0, 1.0))]
        cols = [color("table", 0.6, 0.5, 0.4, 0.6)]
        if not g("use_phantom"):
            return objs, cols
        objs += [
                # 円柱はもともと z 軸向きなので、x まわりに 90° 倒して腕の軸（y）に合わせる
                obj("arm_phantom", SolidPrimitive.CYLINDER, [length, r],
                    c, qmul(q_arm, quat((1, 0, 0), 90))),
                # トレイ（60.6 角、深さ 21）：上面が腕のてっぺん。角が円から少しはみ出す
                obj("tray", SolidPrimitive.BOX, [0.0606, 0.0606, 0.021], at(q_arm, (0, 0, r - 0.0105)), q_arm)]
        # 受け台の両側の板（腕と一緒には回らない）。机から軸の 20mm 上まで
        for s, name in ((1, "cradle_left"), (-1, "cradle_right")):
            objs.append(obj(name, SolidPrimitive.BOX, [0.08, 0.01, c[2] + 0.02],
                            at(q_base, (0, s * (length / 2 + 0.008), (0.02 - c[2]) / 2)), q_base))
        cols += [color("arm_phantom", 0.95, 0.8, 0.7),
                color("tray", 0.3, 0.3, 0.3), color("cradle_left", 0.5, 0.5, 0.55),
                color("cradle_right", 0.5, 0.5, 0.55)]
        return objs, cols

    def run(self):
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("move_group を待っています…")
        objs, cols = self.build()
        req = ApplyPlanningScene.Request()
        req.scene = PlanningScene(is_diff=True, object_colors=cols)
        req.scene.world.collision_objects = objs
        future = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        ok = future.result() is not None and future.result().success
        self.get_logger().info(f"机などを置きました（{len(objs)} 個）" if ok else "置けませんでした")


def main():
    rclpy.init()
    node = Scene()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

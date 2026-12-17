# 計測ノード（D405 の画像から腫瘍を見つけて形を測る）
#   サービス find_tumor      (FindTumor)       腫瘍はどこ？（n_yolo > 1 なら手首合わせ用に楕円を何回か見る）
#            precise_measure (PreciseMeasure)  精密計測: 形・プロファイル・中心・てっぺん
#   トピック debug_image（検出の楕円を描いた画像。rviz や rqt_image_view で見る）
#
# 座標: 中の計算は「計測座標」（X 画像の右、Y 画像の上、Z カメラ側 [mm]）。
#       外に出すときは ROS のカメラ座標（光学フレーム: x 右、y 下、z 前 [m]）に直す。
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PointStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image

from palpation_interfaces.msg import TumorDetection
from palpation_interfaces.srv import FindTumor, PreciseMeasure
from palpation_perception import config, rgb_detect
from palpation_perception.camera_core import Camera
from palpation_perception.frames import pixel_to_point
from palpation_perception.ros_frames import RosFrames


def to_optical(p_mm):
    # 計測座標 [mm] → ROS の光学フレーム [m]
    x, y, z = p_mm
    return Point(x=x / 1000.0, y=-y / 1000.0, z=-z / 1000.0)


def from_optical_dir(v):
    # ROS の光学フレームの向き → 計測座標の向き
    return np.array([v.x, -v.y, -v.z], float)


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("tumor_perception")
        p = lambda name, default: self.declare_parameter(name, default).value
        frames = RosFrames(self, p("color_topic", "/camera/camera/color/image_rect_raw"),
                           p("depth_topic", "/camera/camera/aligned_depth_to_color/image_raw"),
                           p("info_topic", "/camera/camera/color/camera_info"),
                           p("depth_unit_m", 0.001), cb_group=ReentrantCallbackGroup())
        self.frames = frames
        self.cam = Camera(frames)
        self.bridge = CvBridge()
        self.debug_pub = self.create_publisher(Image, "debug_image", 1)
        srv_group = MutuallyExclusiveCallbackGroup()   # 計測は 1 つずつ
        self.create_service(FindTumor, "find_tumor", self.on_find, callback_group=srv_group)
        self.create_service(PreciseMeasure, "precise_measure", self.on_measure, callback_group=srv_group)
        self.get_logger().info("計測の準備ができました（YOLO 読み込み済み）")

    def publish_debug(self):
        if self.cam.last_frame is None:
            return
        color, _, intr = self.cam.last_frame
        img = rgb_detect.draw(color, self.cam.last_detection, intr)
        self.debug_pub.publish(self.bridge.cv2_to_imgmsg(img, "bgr8"))

    def on_find(self, req, res):
        det_msg = TumorDetection()
        det_msg.header.frame_id = self.frames.frame_id
        det_msg.header.stamp = self.get_clock().now().to_msg()
        try:
            det = self.cam.find_tumor(req.n_avg or config.N_AVG_APPROACH)
            self.publish_debug()
            if det is not None:
                X, Y = det.offset_mm
                det_msg.found = True
                det_msg.center = to_optical((X, Y, -det.distance_mm))
                det_msg.confidence = det.conf
                det_msg.aspect = rgb_detect.aspect(det.ellipse)
                det_msg.minor_axis_deg = rgb_detect.minor_axis_deg(det.ellipse)   # 計測座標での向き
                if req.n_yolo > 1:                                                 # 何回か見て向きを平均
                    det_msg.aspect, det_msg.minor_axis_deg = self.cam.yolo_axis()
        except RuntimeError as e:
            self.get_logger().warn(str(e))
        res.detection = det_msg
        return res

    def on_measure(self, req, res):
        dirs = [from_optical_dir(req.gel_side_dir), from_optical_dir(req.fingertip_dir)]
        if min(np.linalg.norm(d) for d in dirs) < 1e-6:
            # 向きが 0 だとプロファイルが1点に縮んで R・r が 0 になる
            res.success, res.message = False, "gel_side_dir と fingertip_dir を指定してください（0 ベクトルです）"
            self.get_logger().warn(res.message)
            return res
        try:
            m = self.cam.precise_measure(dirs, quick=req.quick)
        except RuntimeError as e:
            res.success, res.message = False, str(e)
            self.get_logger().warn(res.message)
            return res
        self.publish_debug()
        stamp = self.get_clock().now().to_msg()
        res.success = True
        res.center = PointStamped(point=to_optical(m.center))
        res.top = PointStamped(point=to_optical(m.top))
        for ps in (res.center, res.top):
            ps.header.frame_id, ps.header.stamp = self.frames.frame_id, stamp
        res.r_mm, res.big_r_mm, res.skin_angle_deg = m.r_mm, m.R_mm, m.skin_angle_deg
        res.minor_axis_deg, res.aspect = m.minor_axis_cam_deg, m.aspect
        res.profile_u = [float(v) for v in m.profile_u]
        res.profile_v = [float(v) for v in m.profile_v]
        res.message = f"R {m.R_mm:.2f} r {m.r_mm:.2f} mm、皮膚の傾き {m.skin_angle_deg:.1f}°"
        self.get_logger().info(res.message)
        return res


def main():
    rclpy.init()
    node = PerceptionNode()
    ex = MultiThreadedExecutor()     # 画像を受けるスレッドと、計測のスレッドを分ける
    ex.add_node(node)
    ex.spin()
    rclpy.shutdown()

# Windows の rs_sender.py から TCP で D405 の画像を受け取り、公式の realsense2_camera と同じトピックで出すノード
#   WSL ＋ usbipd では D405 が実用にならないため、カメラだけ Windows で読む。
#   起動: ros2 launch palpation_perception perception.launch.py driver:=tcp
#   出すもの（公式ノードと同じ）
#     /camera/camera/color/image_rect_raw                  rgb8
#     /camera/camera/aligned_depth_to_color/image_raw      16UC1（1＝1mm）
#     /camera/camera/color/camera_info
#     tf camera_link → camera_color_optical_frame（固定）
import socket
import struct
import threading

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster

NS = "/camera/camera"
OPTICAL = "camera_color_optical_frame"
HEADER = struct.Struct("<4sHH4d5ddII")  # rs_sender.py と同じ並び
MAGIC = b"RSF1"


def recv_exact(conn, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = conn.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("送り側が切断しました")
        got += k
    return bytes(buf)


class RsTcp(Node):
    def __init__(self):
        super().__init__("rs_tcp")
        self.port = self.declare_parameter("port", 5005).value
        self.pub_c = self.create_publisher(Image, NS + "/color/image_rect_raw", qos_profile_sensor_data)
        self.pub_d = self.create_publisher(Image, NS + "/aligned_depth_to_color/image_raw", qos_profile_sensor_data)
        self.pub_i = self.create_publisher(CameraInfo, NS + "/color/camera_info", qos_profile_sensor_data)

        # camera_link（x 前・y 左・z 上）→ 光学フレーム（x 右・y 下・z 前）
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "camera_link", OPTICAL
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = -0.5, 0.5, -0.5, 0.5
        self.tf = StaticTransformBroadcaster(self)
        self.tf.sendTransform(t)

        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("0.0.0.0", self.port))
        self.srv.listen(1)
        self.get_logger().info(f"ポート {self.port} で Windows の rs_sender.py を待っています")
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()

    def loop(self):
        while rclpy.ok():
            conn, addr = self.srv.accept()
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
            self.get_logger().info(f"{addr[0]} からつながりました")
            try:
                while rclpy.ok():
                    self.recv_frame(conn)
            except (ConnectionError, OSError, ValueError) as e:
                self.get_logger().warn(f"受信が止まりました: {e}（つなぎ直しを待ちます）")
            finally:
                conn.close()

    def recv_frame(self, conn):
        h = HEADER.unpack(recv_exact(conn, HEADER.size))
        magic, w, hgt = h[0], h[1], h[2]
        if magic != MAGIC:
            raise ValueError("データの形が合いません（rs_sender.py と rs_tcp_node.py の版を確認）")
        fx, fy, ppx, ppy = h[3:7]
        coeffs = list(h[7:12])
        nc, nd = h[13], h[14]
        color = recv_exact(conn, nc)
        depth = recv_exact(conn, nd)
        stamp = self.get_clock().now().to_msg()  # 受け取った時刻（Windows とは時計がずれるため）
        self.pub_c.publish(self.to_msg(color, w, hgt, "rgb8", 3, stamp))
        self.pub_d.publish(self.to_msg(depth, w, hgt, "16UC1", 2, stamp))
        info = CameraInfo(width=w, height=hgt, distortion_model="plumb_bob")
        info.header.stamp, info.header.frame_id = stamp, OPTICAL
        info.d = coeffs
        info.k = [fx, 0.0, ppx, 0.0, fy, ppy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [fx, 0.0, ppx, 0.0, 0.0, fy, ppy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.pub_i.publish(info)

    @staticmethod
    def to_msg(data, w, h, enc, bpp, stamp):
        m = Image(height=h, width=w, encoding=enc, is_bigendian=0, step=w * bpp)
        m.header.stamp, m.header.frame_id = stamp, OPTICAL
        m.data = data
        return m

    def destroy_node(self):
        self.srv.close()
        super().destroy_node()


def main():
    rclpy.init()
    n = RsTcp()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

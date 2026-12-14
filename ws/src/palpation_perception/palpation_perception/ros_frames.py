# realsense2_camera（公式ノード）のトピックから、カラー画像と深度を受け取る
#   get_frames(n_avg) は元と同じ: 新しく届いた n_avg 枚の深度を画素ごとに中央値で合成して返す
import threading
import time
from collections import deque

import message_filters
import numpy as np
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from palpation_perception.frames import intrinsics_from_camera_info, median_of_frames


class RosFrames:
    def __init__(self, node, color_topic, depth_topic, info_topic, depth_unit_m, cb_group=None):
        self.bridge = CvBridge()
        self.depth_unit_m = depth_unit_m      # 深度画像の 1 の大きさ [m]（16UC1 なら普通 0.001）
        self.intr = None
        self.frame_id = ""
        self.buf = deque(maxlen=30)
        self.cond = threading.Condition()
        self.count = 0
        node.create_subscription(CameraInfo, info_topic, self.on_info, qos_profile_sensor_data, callback_group=cb_group)
        c = message_filters.Subscriber(node, Image, color_topic, qos_profile=qos_profile_sensor_data, callback_group=cb_group)
        d = message_filters.Subscriber(node, Image, depth_topic, qos_profile=qos_profile_sensor_data, callback_group=cb_group)
        self.sync = message_filters.ApproximateTimeSynchronizer([c, d], queue_size=10, slop=0.02)
        self.sync.registerCallback(self.on_pair)

    def on_info(self, msg):
        self.intr = intrinsics_from_camera_info(msg)
        self.frame_id = msg.header.frame_id

    def on_pair(self, color_msg, depth_msg):
        color = self.bridge.imgmsg_to_cv2(color_msg, "bgr8")
        depth = self.bridge.imgmsg_to_cv2(depth_msg)
        depth_m = depth.astype(np.float32) * (1.0 if depth.dtype == np.float32 else self.depth_unit_m)
        with self.cond:
            self.buf.append((color, depth_m))
            self.count += 1
            self.cond.notify_all()

    def get_frames(self, n_avg, timeout=15.0):
        # timeout: WSL ＋ usbipd ではフレームが 1 秒に 3 枚くらいしか来ないことがあるので長めにしてある
        # 呼んだ後に届いた n_avg 組を使う（動いている途中の古いフレームを混ぜない）
        with self.cond:
            start = self.count
            end_t = time.time() + timeout
            while self.count - start < n_avg:
                left = end_t - time.time()
                if left <= 0:
                    raise RuntimeError("D405 の画像が届きません（realsense2_camera が起動しているか確認）")
                self.cond.wait(left)
            frames = list(self.buf)[-n_avg:]
        if self.intr is None:
            raise RuntimeError("camera_info がまだ届いていません")
        color = frames[-1][0]
        return color, median_of_frames([d for _, d in frames]), self.intr

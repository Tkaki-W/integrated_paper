# Windows で D405 を読んで、WSL（Docker）の rs_tcp_node に TCP で送るスクリプト
#   WSL ＋ usbipd だと D405 の画像が途中で切れるため、カメラだけ Windows で読む。
#   準備（Windows、1回だけ）:  pip install pyrealsense2 numpy
#   使い方:
#     1. WSL のコンテナで  ros2 launch palpation_perception perception.launch.py driver:=tcp
#     2. Windows で        python rs_sender.py            （既定 1280x720 15fps）
#                          python rs_sender.py --fps 30 --host 127.0.0.1 --port 5005
#   WSL は Windows の localhost を中に転送するので、送り先は 127.0.0.1 のままでよい。
#   D405 は usbipd で WSL に貸し出していない状態にしておくこと（usbipd detach / unbind）。
import argparse
import socket
import struct
import time

import numpy as np
import pyrealsense2 as rs

# 1フレームの頭に付ける情報（受け側 rs_tcp_node.py と同じ並び）
#   magic, 幅, 高さ, fx, fy, ppx, ppy, 歪み係数5つ, 時刻[s], カラーのバイト数, 深度のバイト数
HEADER = struct.Struct("<4sHH4d5ddII")
MAGIC = b"RSF1"


def open_camera(w, h, fps):
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
    cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
    prof = pipe.start(cfg)
    ds = prof.get_device().first_depth_sensor()
    # プリセット Default、自動露出。深度の単位（depth_units）はいじらない：
    #   動き出した後に変えると「設定は 1mm なのに中身は 0.1mm 単位」になることがあった（深度が 10 倍になる）。
    #   単位は下の送信ループで、フレームごとに get_units() を読んで mm に直す
    for opt, val in ((rs.option.visual_preset, 1), (rs.option.enable_auto_exposure, 1)):
        if ds.supports(opt):
            try:
                ds.set_option(opt, val)
            except RuntimeError as e:
                print(f"{opt} を設定できません: {e}")
    scale = ds.get_depth_scale()
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    print(f"D405 を開きました: {w}x{h} {fps}fps、深度の単位 {scale} m")
    return pipe, rs.align(rs.stream.color), scale, intr


def connect(host, port):
    while True:
        try:
            s = socket.create_connection((host, port), timeout=3)
            s.settimeout(None)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"{host}:{port} につながりました")
            return s
        except OSError:
            print(f"{host}:{port} に待ち受けがありません。WSL 側で driver:=tcp を起動してください（2秒後に再接続）")
            time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=15)
    a = ap.parse_args()

    pipe, align, scale, intr = open_camera(a.width, a.height, a.fps)
    sock = connect(a.host, a.port)
    n, t0 = 0, time.time()
    units = None
    try:
        while True:
            fs = align.process(pipe.wait_for_frames(5000))
            c, d = fs.get_color_frame(), fs.get_depth_frame()
            if not c or not d:
                continue
            color = np.asanyarray(c.get_data()).tobytes()
            depth = np.asanyarray(d.get_data())
            u = d.get_units()              # このフレームの深度の単位 [m]（D405 は普通 0.0001 ＝ 0.1mm）
            if u != units:
                print(f"深度の単位: {u} m（mm に直して送ります）")
                units = u
            if abs(u - 0.001) > 1e-9:      # mm にそろえる
                depth = np.clip(depth.astype(np.float64) * u * 1000.0, 0, 65535).astype(np.uint16)
            depth = depth.tobytes()
            head = HEADER.pack(MAGIC, intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy,
                               *list(intr.coeffs)[:5], time.time(), len(color), len(depth))
            try:
                sock.sendall(head + color + depth)
            except OSError:
                print("接続が切れました。つなぎ直します")
                sock.close()
                sock = connect(a.host, a.port)
                continue
            n += 1
            if time.time() - t0 >= 5:
                print(f"{n / (time.time() - t0):.1f} fps で送信中")
                n, t0 = 0, time.time()
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
        sock.close()


if __name__ == "__main__":
    main()

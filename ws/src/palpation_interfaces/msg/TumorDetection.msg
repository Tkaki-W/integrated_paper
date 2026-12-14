# YOLO の検出（FindTumor の返事）。座標はカメラの光学フレーム（x 右・y 下・z 前）
std_msgs/Header header
bool found
geometry_msgs/Point center      # 楕円の内側の深度で求めた腫瘍中心 [m]
float64 aspect                  # 長軸 ÷ 短軸
float64 minor_axis_deg          # 画像の中の短軸の向き
float64 confidence

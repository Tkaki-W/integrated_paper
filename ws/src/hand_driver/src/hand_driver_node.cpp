// ハンド（サーボ 16 個、GS2D プロトコル）の ROS 2 ノード
//
//   （名前空間 /hand で起動）
//   サービス  set_stance    (SetStance)   スライド [mm]・ロール [deg] で構える
//            lift_fingers   (LiftFingers) ゲル指・パッド指を上げる
//   アクション pinch         (Pinch)       つまむ → 保持 → 離す。途中で止める（cancel）とすぐ離す
//   サービス  play_motion   (PlayMotion)  config/motions/<name>.yaml の決まった動きを再生（先輩のデモ）
//   トピック  joint_states   (sensor_msgs/JointState) 指の関節の今の位置（URDF の向き・単位 rad, m）
//   トピック  joint_command  (sensor_msgs/JointState) 受け取った関節をその位置へ動かす（URDF の名前・単位）
//            範囲の外は範囲の端にそろえる。rviz のスライダーで実機を動かすときにも使う（display.launch.py teleop:=true）
//
// 単位の換算（サーボの生の値は 0.1deg・0.1mm）
//   ロール：ゲル指（ID2）＝ −10 × 角度、パッド指（ID5）＝ ＋10 × 角度
//   スライド：ゲル指（ID3）＝ 30 ＋ (s − 5) × 10、パッド指（ID6）＝ 30 ＋ (s_pad − 5) × 10
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <thread>

#include "hand_driver/hand_robot.hpp"
#include "palpation_interfaces/action/pinch.hpp"
#include "palpation_interfaces/srv/lift_fingers.hpp"
#include "palpation_interfaces/srv/play_motion.hpp"
#include "palpation_interfaces/srv/set_stance.hpp"
#include "ament_index_cpp/get_package_share_directory.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "yaml-cpp/yaml.h"

using namespace std::chrono_literals;
using palpation_interfaces::action::Pinch;
using palpation_interfaces::srv::LiftFingers;
using palpation_interfaces::srv::PlayMotion;
using palpation_interfaces::srv::SetStance;
using GoalHandlePinch = rclcpp_action::ServerGoalHandle<Pinch>;

namespace hand_driver {

constexpr uint8_t FLEX_GEL = 1, ROLL_GEL = 2, SLIDE_GEL = 3, FLEX_PAD = 4, ROLL_PAD = 5, SLIDE_PAD = 6;

// joint_states に出す関節（palpation_description の URDF と同じ名前・向き）
//   slide：CAD の位置から外側へ [m]、roll：内側が＋、flex：下が＋ [rad]
//   to_urdf(生の値) で換算する。向きはロボットハンドメモで確認済み
struct JointConv {
  std::string name;
  double (*to_urdf)(int);     // サーボの生の値（0.1deg・0.1mm）→ URDF（rad・m）
  int (*from_urdf)(double);   // URDF → 生の値
  int lo, hi;                 // 動かしてよい生の値の範囲（joint_command で使う）
};
constexpr double kDeg = M_PI / 180.0;
inline int rnd(double x) { return static_cast<int>(std::lround(x)); }
// 範囲: スライドは機構の内側〜外側の限界。ロールは ±90°。屈曲は ±45°（TODO: 実機で広げてよいか確認）
const std::map<uint8_t, JointConv> kJoints = {
    {SLIDE_GEL, {"gel_slide", [](int v) { return ((v - 30) / 10.0 + 5.0) * 1e-3; },
                              [](double x) { return rnd(30 + (x * 1e3 - 5.0) * 10); }, 30, 191}},
    {SLIDE_PAD, {"pad_slide", [](int v) { return ((v - 30) / 10.0 + 5.0) * 1e-3; },
                              [](double x) { return rnd(30 + (x * 1e3 - 5.0) * 10); }, 30, 198}},
    {ROLL_GEL,  {"gel_roll",  [](int v) { return -v / 10.0 * kDeg; }, [](double x) { return rnd(-x / kDeg * 10); }, -900, 900}},
    {ROLL_PAD,  {"pad_roll",  [](int v) { return  v / 10.0 * kDeg; }, [](double x) { return rnd( x / kDeg * 10); }, -900, 900}},
    {FLEX_GEL,  {"gel_flex",  [](int v) { return  v / 10.0 * kDeg; }, [](double x) { return rnd( x / kDeg * 10); }, -450, 450}},
    {FLEX_PAD,  {"pad_flex",  [](int v) { return -v / 10.0 * kDeg; }, [](double x) { return rnd(-x / kDeg * 10); }, -450, 450}},
    {15,        {"gel_flex2", [](int v) { return  v / 10.0 * kDeg; }, [](double x) { return rnd( x / kDeg * 10); }, -450, 450}},
    {16,        {"pad_flex2", [](int v) { return -v / 10.0 * kDeg; }, [](double x) { return rnd(-x / kDeg * 10); }, -450, 450}},
    // ①・④の外側の指（ロボットハンドメモ）。URDF では「下向き・内向きが＋」にそろえる。範囲は ±45°
#define AUX(id, nm, sg) {id, {nm, [](int v) { return sg * v / 10.0 * kDeg; }, [](double x) { return rnd(sg * x / kDeg * 10); }, -450, 450}}
    AUX(7,  "f1_root", +1),   // ①付け根角（下向き＋）
    AUX(8,  "f1_j3",   +1),   // ①第三関節（内向き＋）
    AUX(9,  "f1_j2",   +1),   // ①第二関節（下向き＋）
    AUX(10, "f1_j1",   -1),   // ①第一関節（下向き−）
    AUX(11, "f4_root", -1),   // ④付け根角（下向き−）
    AUX(12, "f4_j3",   -1),   // ④第三関節（内向き−）
    AUX(13, "f4_j2",   -1),   // ④第二関節（下向き−）
    AUX(14, "f4_j1",   +1),   // ④第一関節（下向き＋）
#undef AUX
};

class HandDriverNode : public rclcpp::Node {
public:
  HandDriverNode() : Node("hand_driver") {
    port_ = declare_parameter("port", std::string("/dev/ttyUSB0"));
    joint_move_ms_ = declare_parameter("joint_move_ms", 1000);
    margin_ms_ = declare_parameter("margin_ms", 300);
    pinch_target_ = declare_parameter("pinch_target", 180);
    release_target_ = declare_parameter("release_target", -30);
    pinch_move_ms_ = declare_parameter("pinch_move_ms", 1000);
    release_move_ms_ = declare_parameter("release_move_ms", 1000);
    pinch_hold_ms_ = declare_parameter("pinch_hold_ms", 5000);
    motions_dir_ = declare_parameter("motions_dir",
        ament_index_cpp::get_package_share_directory("hand_driver") + "/config/motions");
    startup_motion_ = declare_parameter("startup_motion", std::string(""));
    command_move_ms_ = declare_parameter("command_move_ms", 300);
    home_move_ms_ = declare_parameter("home_move_ms", 2000);
    auto currents = declare_parameter("currents", std::vector<int64_t>{80, 50, 50, 50, 50, 50, 350, 100,
                                                                        50, 50, 350, 100, 50, 50, 50, 50});

    js_pub_ = create_publisher<sensor_msgs::msg::JointState>("joint_states", 10);
    robot_.open(port_, [this](const std::vector<IdValue>& p) { publishPositions(p); });

    // 初期化: トルク ON → 電流の上限 → バッファを空に → 振動 0。全関節 0 へは goHome()（起動後に別スレッドで）
    std::vector<IdValue> cur;
    for (size_t i = 0; i < currents.size(); i++) cur.emplace_back(static_cast<uint8_t>(i + 1), static_cast<int>(currents[i]));
    robot_.setTorque(true);
    robot_.writeCurrent(cur);
    robot_.executeCommand(0);
    robot_.setFrequency(0);
    RCLCPP_INFO(get_logger(), "ハンドにつなぎました: %s", port_.c_str());

    // 動きを待つ処理（サービス・アクション）と、位置の読み取りが別スレッドで同時に動けるようにする
    cb_group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    poll_timer_ = create_wall_timer(100ms, [this] { robot_.readPosition(); }, cb_group_);
    stance_srv_ = create_service<SetStance>(
        "set_stance", [this](const SetStance::Request::SharedPtr q, SetStance::Response::SharedPtr r) { onSetStance(q, r); },
        rclcpp::ServicesQoS(), cb_group_);
    lift_srv_ = create_service<LiftFingers>(
        "lift_fingers", [this](const LiftFingers::Request::SharedPtr q, LiftFingers::Response::SharedPtr r) { onLift(q, r); },
        rclcpp::ServicesQoS(), cb_group_);
    motion_srv_ = create_service<PlayMotion>(
        "play_motion", [this](const PlayMotion::Request::SharedPtr q, PlayMotion::Response::SharedPtr r) {
          if (busy_.exchange(true)) { r->success = false; r->message = "ほかの動きの途中"; return; }
          r->success = playMotion(q->name, r->message);
          busy_ = false;
        },
        rclcpp::ServicesQoS(), cb_group_);
    rclcpp::SubscriptionOptions sub_opt;
    sub_opt.callback_group = cb_group_;
    cmd_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "joint_command", 10, [this](const sensor_msgs::msg::JointState::SharedPtr m) { onJointCommand(*m); }, sub_opt);
    pinch_srv_ = rclcpp_action::create_server<Pinch>(
        this, "pinch",
        [this](const rclcpp_action::GoalUUID&, std::shared_ptr<const Pinch::Goal>) {
          return busy_ ? rclcpp_action::GoalResponse::REJECT : rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
        },
        [](const std::shared_ptr<GoalHandlePinch>) { return rclcpp_action::CancelResponse::ACCEPT; },
        [this](const std::shared_ptr<GoalHandlePinch> gh) { std::thread([this, gh] { executePinch(gh); }).detach(); },
        rcl_action_server_get_default_options(), cb_group_);
  }

  ~HandDriverNode() override { robot_.close(); }

  // 起動時の動き（config の startup_motion）。空なら何もしない
  // 全関節を 0 へ（スライドは 30）。16 個を一度に一気に動かすと、電流が一度に流れて電源の電圧が落ち、
  // 全サーボがアラーム（赤い点滅）でトルクを切ることがあった → 指ごとに分けて、home_move_ms かけてゆっくり動かす
  void goHome() {
    busy_ = true;
    const std::vector<std::vector<uint8_t>> groups = {
        {FLEX_GEL, ROLL_GEL, SLIDE_GEL, 15}, {FLEX_PAD, ROLL_PAD, SLIDE_PAD, 16}, {7, 8, 9, 10}, {11, 12, 13, 14}};
    for (auto& g : groups) {
      std::vector<IdValue> home;
      for (uint8_t id : g) home.emplace_back(id, (id == SLIDE_GEL || id == SLIDE_PAD) ? 30 : 0);   // スライドは内側の限界より少し外
      robot_.setJoints(home, static_cast<uint16_t>(home_move_ms_));
      std::this_thread::sleep_for(std::chrono::milliseconds(home_move_ms_ + margin_ms_));
    }
    busy_ = false;
    RCLCPP_INFO(get_logger(), "初期位置へ動かしました");
  }

  void playStartupMotion() {
    if (startup_motion_.empty()) return;
    std::string msg;
    busy_ = true;
    playMotion(startup_motion_, msg);
    busy_ = false;
  }

private:
  void onSetStance(const SetStance::Request::SharedPtr q, SetStance::Response::SharedPtr r) {
    int roll_gel = static_cast<int>(std::lround(-10 * q->roll));
    int roll_pad = static_cast<int>(std::lround(10 * q->roll));
    int slide_gel = static_cast<int>(std::lround(30 + (q->slide - 5) * 10));
    int slide_pad = static_cast<int>(std::lround(30 + (q->slide_pad - 5) * 10));
    // 範囲のチェック
    if (slide_gel < 30 || slide_gel > 191 || slide_pad < 30 || slide_pad > 198 || std::abs(roll_pad) > 900) {
      r->success = false;
      r->message = "範囲の外: slide " + std::to_string(slide_gel) + " slide_pad " + std::to_string(slide_pad) +
                   " roll " + std::to_string(roll_pad);
      RCLCPP_WARN(get_logger(), "%s", r->message.c_str());
      return;
    }
    RCLCPP_INFO(get_logger(), "構え: ID2 %d ID5 %d ID3 %d ID6 %d", roll_gel, roll_pad, slide_gel, slide_pad);
    moveJoints({{ROLL_GEL, roll_gel}, {ROLL_PAD, roll_pad}, {SLIDE_GEL, slide_gel}, {SLIDE_PAD, slide_pad}}, r->success, r->message);
  }

  // 関節を名前で指定して動かす。知らない名前（アームの関節など）は無視、範囲の外は端にそろえる
  void onJointCommand(const sensor_msgs::msg::JointState& m) {
    if (busy_) return;                                   // つまみ・構えの途中は受け付けない
    std::vector<IdValue> targets;
    for (size_t i = 0; i < m.name.size() && i < m.position.size(); i++) {
      for (auto& [id, c] : kJoints) {
        if (c.name != m.name[i]) continue;
        int v = c.from_urdf(m.position[i]);
        int clamped = std::clamp(v, c.lo, c.hi);
        if (clamped != v) RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s は範囲の外なので端にそろえました（%d → %d）",
                                               c.name.c_str(), v, clamped);
        targets.emplace_back(id, clamped);
      }
    }
    if (targets.empty() || targets == last_command_) return;   // 同じ指令をくり返し送らない（スライダーは 10Hz で出し続ける）
    last_command_ = targets;
    robot_.setJoints(targets, static_cast<uint16_t>(command_move_ms_));
  }

  void onLift(const LiftFingers::Request::SharedPtr q, LiftFingers::Response::SharedPtr r) {
    int v = static_cast<int>(std::lround(10 * q->deg));   // ゲル指は下向き＋、パッド指は下向き−
    moveJoints({{FLEX_GEL, -v}, {FLEX_PAD, v}}, r->success, r->message);
  }

  void moveJoints(const std::vector<IdValue>& m, bool& ok, std::string& msg) {
    if (busy_.exchange(true)) { ok = false; msg = "ほかの動きの途中"; return; }
    robot_.setJoints(m, static_cast<uint16_t>(joint_move_ms_));
    std::this_thread::sleep_for(std::chrono::milliseconds(joint_move_ms_ + margin_ms_));
    busy_ = false;
    ok = true;
  }

  // つまむ → 保持 → 離す（元: RL_TRAINING_MODE 2 のループの中身）
  void executePinch(const std::shared_ptr<GoalHandlePinch> gh) {
    auto result = std::make_shared<Pinch::Result>();
    if (busy_.exchange(true)) { result->message = "ほかの動きの途中"; gh->abort(result); return; }
    auto fb = std::make_shared<Pinch::Feedback>();
    auto phase = [&](const char* name) { fb->phase = name; gh->publish_feedback(fb); RCLCPP_INFO(get_logger(), "つまみ: %s", name); };
    // 待つ間も cancel を見る。止められたら false
    auto wait = [&](int ms) {
      auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
      while (std::chrono::steady_clock::now() < end) {
        if (gh->is_canceling()) return false;
        std::this_thread::sleep_for(20ms);
      }
      return true;
    };

    const bool gel_only = gh->get_goal()->gel_only;   // 1本で押すときはパッド指を動かさない
    phase("closing");
    robot_.pinchTo(pinch_target_, static_cast<uint16_t>(pinch_move_ms_), gel_only);
    bool ok = wait(pinch_move_ms_ + margin_ms_);
    if (ok) { phase("holding"); ok = wait(pinch_hold_ms_); }
    phase("releasing");                     // 止められても、必ず離す
    robot_.pinchTo(release_target_, static_cast<uint16_t>(release_move_ms_), gel_only);
    std::this_thread::sleep_for(std::chrono::milliseconds(release_move_ms_ + margin_ms_));
    busy_ = false;

    result->success = ok;
    if (ok) { gh->succeed(result); }
    else { result->message = "途中で止めたので離しました"; gh->canceled(result); }
  }

  // 決まった動きを再生（元: Motion.cpp の PlayMotion）。buffered 系は積んでから最後にまとめて実行する
  bool playMotion(const std::string& name, std::string& msg) {
    YAML::Node steps;
    try {
      steps = YAML::LoadFile(motions_dir_ + "/" + name + ".yaml")["steps"];
    } catch (const std::exception& e) {
      msg = "動きのファイルを読めません: " + name + "（" + e.what() + "）";
      RCLCPP_ERROR(get_logger(), "%s", msg.c_str());
      return false;
    }
    RCLCPP_INFO(get_logger(), "動きを再生: %s（%zu 個）", name.c_str(), steps.size());
    robot_.executeCommand(0);
    int buffered_ms = 0;
    for (const auto& st : steps) {
      std::string type = st["type"].as<std::string>();
      int ms = st["ms"].as<int>();
      std::vector<IdValue> j;
      for (const auto& p : st["joints"]) j.emplace_back(static_cast<uint8_t>(p[0].as<int>()), p[1].as<int>());
      if (type == "position") {
        robot_.writePosition(j);
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
      } else if (type == "current") {
        robot_.writeCurrent(j);
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
      } else if (type == "buffered") {
        robot_.moveWithTime(j, static_cast<uint16_t>(ms));
        buffered_ms += ms;
      } else if (type == "buffered_current") {
        robot_.currentWithTime(j, static_cast<uint16_t>(ms));
        buffered_ms += ms;
      } else if (type == "sweep") {
        // 同じ ID が 2 回出てくる: 1 回目が始め、2 回目が終わり。10ms ごとに直線で補間
        std::map<uint8_t, int> start, goal;
        for (auto& [id, v] : j) (start.count(id) ? goal[id] : start[id]) = v;
        for (int t = 0; t <= ms; t += 10) {
          std::vector<IdValue> pose;
          for (auto& [id, g] : goal) pose.emplace_back(id, start[id] + static_cast<int>(double(g - start[id]) * t / ms));
          robot_.writePosition(pose);
          std::this_thread::sleep_for(10ms);
        }
      } else {
        msg = "知らない type: " + type;
        RCLCPP_ERROR(get_logger(), "%s", msg.c_str());
        return false;
      }
    }
    if (buffered_ms > 0) {
      robot_.executeCommand(1);   // 積んだ動きをまとめて実行
      std::this_thread::sleep_for(std::chrono::milliseconds(buffered_ms + margin_ms_));
    }
    msg = "再生しました: " + name;
    return true;
  }

  void publishPositions(const std::vector<IdValue>& pos) {
    sensor_msgs::msg::JointState js;
    js.header.stamp = now();
    for (auto& [id, v] : pos) {
      auto it = kJoints.find(id);
      if (it == kJoints.end()) continue;
      js.name.push_back(it->second.name);
      js.position.push_back(it->second.to_urdf(v));   // 0.1deg・0.1mm の生の値 → URDF の rad・m
    }
    if (!js.name.empty()) js_pub_->publish(js);
  }

  HandRobot robot_;
  std::string port_, motions_dir_, startup_motion_;
  std::vector<IdValue> last_command_;
  int64_t command_move_ms_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr cmd_sub_;
  int64_t home_move_ms_, joint_move_ms_, margin_ms_, pinch_target_, release_target_, pinch_move_ms_, release_move_ms_, pinch_hold_ms_;
  std::atomic<bool> busy_{false};
  rclcpp::CallbackGroup::SharedPtr cb_group_;
  rclcpp::TimerBase::SharedPtr poll_timer_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr js_pub_;
  rclcpp::Service<SetStance>::SharedPtr stance_srv_;
  rclcpp::Service<LiftFingers>::SharedPtr lift_srv_;
  rclcpp::Service<PlayMotion>::SharedPtr motion_srv_;
  rclcpp_action::Server<Pinch>::SharedPtr pinch_srv_;
};

}  // namespace hand_driver

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<hand_driver::HandDriverNode>();
  rclcpp::executors::MultiThreadedExecutor exec;
  exec.add_node(node);
  std::thread([node] { node->goHome(); node->playStartupMotion(); }).detach();   // 初期位置へゆっくり → 起動時の動き（あれば）
  exec.spin();
  rclcpp::shutdown();
  return 0;
}

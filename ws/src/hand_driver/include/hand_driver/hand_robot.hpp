// ハンドに命令を送るクラス（元: Robot.hpp ＋ Motion.cpp の tummiPartial）。ROS には依存しない
#pragma once
#include <atomic>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "hand_driver/gs2d_protocol.hpp"
#include "hand_driver/serial_port.hpp"

namespace hand_driver {

using IdValue = std::pair<uint8_t, int>;   // (サーボの ID, 値)

class HandRobot {
public:
  ~HandRobot() { close(); }

  // positions: readPosition の返事が来るたびに (ID, 位置) の一覧を渡す
  void open(const std::string& device, std::function<void(const std::vector<IdValue>&)> on_position) {
    serial_.open(device);
    on_position_ = std::move(on_position);
    protocol_.callback = [this](const Gs2dPacket& p) { onPacket(p); };
    running_ = true;
    reader_ = std::thread([this] { readLoop(); });
  }

  void close() {
    running_ = false;
    if (reader_.joinable()) reader_.join();
    serial_.close();
  }

  void setTorque(bool on) { send(Instructions::torqueEnable, {static_cast<uint8_t>(on ? 1 : 0)}); }
  void executeCommand(uint8_t flag) { send(Instructions::execute, {flag}); }
  void setFrequency(int hz) { send(Instructions::setVibrationFrequency, le16(hz)); }
  void readPosition() { send(Instructions::readPosition, {}); }
  void writeCurrent(const std::vector<IdValue>& c) { send(Instructions::writeCurrent, pack(c)); }
  void writePosition(const std::vector<IdValue>& m) { send(Instructions::writePosition, pack(m)); }

  void vibrationEnable(bool on) {
    sendRaw(static_cast<uint8_t>(Instructions::setVibrationEnable) | static_cast<uint8_t>(Instructions::registerCommand),
            {static_cast<uint8_t>(on ? 1 : 0), 0, 0});
  }

  // 位置の指令を delay_ms かけて動く命令としてバッファに積む（元: convertMotionToCommand）
  void moveWithTime(const std::vector<IdValue>& m, uint16_t delay_ms) {
    auto d = pack(m);
    auto t = le16(delay_ms);
    d.insert(d.end(), t.begin(), t.end());
    sendRaw(static_cast<uint8_t>(Instructions::writePosition) | static_cast<uint8_t>(Instructions::registerCommand), d);
  }

  // 電流の上限を delay_ms の命令としてバッファに積む（元: PlayMotion の instruction 4）
  void currentWithTime(const std::vector<IdValue>& m, uint16_t delay_ms) {
    auto d = pack(m);
    auto t = le16(delay_ms);
    d.insert(d.end(), t.begin(), t.end());
    sendRaw(static_cast<uint8_t>(Instructions::writeCurrent) | static_cast<uint8_t>(Instructions::registerCommand), d);
  }

  // 関節を動かす（元: SetJointsFromPython の送る部分）
  void setJoints(const std::vector<IdValue>& m, uint16_t move_ms) {
    executeCommand(0);
    executeCommand(1);
    moveWithTime(m, move_ms);
  }

  // つまむ指（ID1・ID4）を target に（元: tummiPartial）。gel_only ならゲル指（ID1）だけ
  void pinchTo(int target, uint16_t move_ms, bool gel_only = false) {
    executeCommand(0);
    vibrationEnable(false);
    executeCommand(1);
    if (gel_only) moveWithTime({{1, target}}, move_ms);
    else moveWithTime({{1, target}, {4, -target}}, move_ms);
  }

private:
  static std::vector<uint8_t> le16(int v) { return {static_cast<uint8_t>(v & 0xFF), static_cast<uint8_t>((v >> 8) & 0xFF)}; }
  static std::vector<uint8_t> pack(const std::vector<IdValue>& m) {
    std::vector<uint8_t> d;
    for (auto& [id, v] : m) { d.push_back(id); auto b = le16(v); d.insert(d.end(), b.begin(), b.end()); }
    return d;
  }
  void send(Instructions ins, const std::vector<uint8_t>& d) { sendRaw(static_cast<uint8_t>(ins), d); }
  void sendRaw(uint8_t ins, const std::vector<uint8_t>& d) {
    auto pkt = Gs2dProtocol::generateCommand(ins, d);
    std::lock_guard<std::mutex> lk(write_mtx_);   // 複数のスレッドから送っても混ざらないように
    serial_.write(pkt.data(), static_cast<int>(pkt.size()));
  }

  void readLoop() {
    uint8_t buf[1024];
    while (running_) {
      int n = serial_.read(buf, sizeof(buf), 50);
      for (int i = 0; i < n; i++) protocol_.processByte(buf[i]);
    }
  }

  void onPacket(const Gs2dPacket& p) {
    // 返事の命令は 送った命令 + 0x80
    if (static_cast<uint8_t>(p.instruction - 0x80) != static_cast<uint8_t>(Instructions::readPosition)) return;
    std::vector<IdValue> pos;
    for (size_t i = 0; i + 2 < p.data.size(); i += 3) {
      int16_t v = static_cast<int16_t>(p.data[i + 1] | (p.data[i + 2] << 8));
      pos.emplace_back(p.data[i], v);
    }
    if (on_position_) on_position_(pos);
  }

  SerialPort serial_;
  Gs2dProtocol protocol_;
  std::mutex write_mtx_;
  std::thread reader_;
  std::atomic<bool> running_{false};
  std::function<void(const std::vector<IdValue>&)> on_position_;
};

}  // namespace hand_driver

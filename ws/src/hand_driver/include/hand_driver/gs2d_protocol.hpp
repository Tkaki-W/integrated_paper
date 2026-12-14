// ハンドのマイコンとの通信の形（元: Gs2dCommand.hpp・Instruction.hpp。中身は同じ）
//   送る: 0xFF 0xFD 長さ(Lo) 長さ(Hi) 命令 パラメータ… チェックサム（ここまでの和の下位 8bit）
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

namespace hand_driver {

enum class Instructions : uint8_t {
  execute = 0x06,
  encoderEnable = 0x07,
  torqueEnable = 0x10,             // 全体のトルクの ON/OFF
  writeCurrent = 0x11,
  writePositionWithTime = 0x13,
  writePosition = 0x14,            // 位置の指令。単位は 0.1deg か 0.1mm
  readPosition = 0x24,             // 全サーボの今の位置
  readEncoder = 0x2A,
  setVibrationEnable = 0x3B,
  setVibrationFrequency = 0x3E,
  registerCommand = 0b01000000,    // 命令をすぐ実行せず、バッファに積む
};

struct Gs2dPacket {
  uint8_t instruction;
  std::vector<uint8_t> data;
};

class Gs2dProtocol {
public:
  std::function<void(const Gs2dPacket&)> callback;

  static std::vector<uint8_t> generateCommand(uint8_t instruction, const std::vector<uint8_t>& param) {
    std::vector<uint8_t> out = {0xFF, 0xFD, static_cast<uint8_t>(param.size() + 2), 0x00, instruction};
    out.insert(out.end(), param.begin(), param.end());
    out.push_back(0);
    out.back() = checkSum(out);
    return out;
  }

  // 受け取った 1 バイトずつ渡す。1 つの命令がそろったら callback を呼ぶ
  void processByte(uint8_t b) {
    if (status_ == 0) buf_.clear();
    buf_.push_back(b);
    switch (status_) {
      case 0: status_ = (b == 0xFF) ? 1 : 0; break;
      case 1: status_ = (b == 0xFD) ? 2 : 0; break;
      case 2: length_ = b; status_ = 3; break;
      case 3: length_ += (b << 8); status_ = 4; break;
      case 4: instruction_ = b; status_ = (length_ == 2) ? 6 : 5; break;
      case 5: if (static_cast<int>(buf_.size()) == length_ + 3) status_ = 6; break;
      case 6: {
        status_ = 0;
        if (b != checkSum(buf_)) break;
        Gs2dPacket p{instruction_, std::vector<uint8_t>(buf_.begin() + 5, buf_.begin() + length_ + 3)};
        if (callback) callback(p);
        break;
      }
    }
  }

private:
  static uint8_t checkSum(const std::vector<uint8_t>& d) {
    uint32_t s = 0;
    for (size_t i = 0; i + 1 < d.size(); i++) s += d[i];
    return static_cast<uint8_t>(s & 0xFF);
  }
  int status_ = 0;
  int length_ = 0;
  uint8_t instruction_ = 0;
  std::vector<uint8_t> buf_;
};

}  // namespace hand_driver

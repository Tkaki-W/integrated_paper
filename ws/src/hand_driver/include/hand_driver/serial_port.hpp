// Linux のシリアルポート（元: WindowsSerial.hpp）。1Mbps・8bit・パリティなし・ストップ1・フロー制御なし
#pragma once
#include <fcntl.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace hand_driver {

class SerialPort {
public:
  ~SerialPort() { close(); }

  void open(const std::string& device) {
    fd_ = ::open(device.c_str(), O_RDWR | O_NOCTTY);
    if (fd_ < 0) throw std::runtime_error("シリアルポートを開けません: " + device);
    termios tio{};
    if (tcgetattr(fd_, &tio) != 0) throw std::runtime_error("tcgetattr に失敗: " + device);
    cfmakeraw(&tio);                       // バイナリそのまま（XON/XOFF なし）
    cfsetispeed(&tio, B1000000);
    cfsetospeed(&tio, B1000000);
    tio.c_cflag &= ~(CSTOPB | PARENB | CRTSCTS);   // ストップ 1・パリティなし・RTS/CTS なし
    tio.c_cflag |= CS8 | CLOCAL | CREAD;
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;
    if (tcsetattr(fd_, TCSANOW, &tio) != 0) throw std::runtime_error("tcsetattr に失敗: " + device);
    tcflush(fd_, TCIOFLUSH);               // 送受信のバッファを空にする
  }

  bool isOpen() const { return fd_ >= 0; }

  void close() {
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
  }

  // 届いている分だけ読む（timeout_ms 待っても来なければ 0）
  int read(uint8_t* buf, int size, int timeout_ms) {
    if (fd_ < 0) return -1;
    pollfd p{fd_, POLLIN, 0};
    int r = ::poll(&p, 1, timeout_ms);
    if (r <= 0) return r;
    return static_cast<int>(::read(fd_, buf, size));
  }

  bool write(const uint8_t* data, int size) {
    if (fd_ < 0) return false;
    int done = 0;
    while (done < size) {
      ssize_t n = ::write(fd_, data + done, size - done);
      if (n < 0) return false;
      done += static_cast<int>(n);
    }
    return true;
  }

private:
  int fd_ = -1;
};

}  // namespace hand_driver

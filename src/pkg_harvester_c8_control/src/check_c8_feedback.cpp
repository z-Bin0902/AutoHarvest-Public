// Commission a connected C8 without constructing a control session or sending CAN frames.
#include "pkg_harvester_c8_control/protocol.hpp"
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <iostream>

using namespace autohar_c8;
using Clock = std::chrono::steady_clock;

int main(int argc, char ** argv)
{
  const bool keyboard = argc == 5 && std::string(argv[4]) == "--keyboard-admission";
  if (argc != 4 && !keyboard) {
    std::cerr << "usage: check_c8_feedback INTERFACE SAMPLE_SECONDS FRESHNESS_SECONDS [--keyboard-admission]\n";
    return 2;
  }
  double duration, timeout;
  try {
    duration = std::stod(argv[2]);
    timeout = std::stod(argv[3]);
  } catch (const std::exception &) { return 2; }
  if (!(duration >= 1 && duration <= 120 && timeout > 0 && timeout <= 0.5)) { return 2; }
  const unsigned int index = if_nametoindex(argv[1]);
  if (index == 0) { std::perror("CAN interface"); return 2; }
  const int fd = socket(PF_CAN, SOCK_RAW | SOCK_CLOEXEC | SOCK_NONBLOCK, CAN_RAW);
  if (fd < 0) { std::perror("CAN socket"); return 2; }
  const std::array<canid_t, 5> ids{WALK_STATUS, CONTROL_STATUS, DRIVE_STATUS, WALK_CMD, STEER_CMD};
  std::array<can_filter, 5> filters{};
  for (size_t i = 0; i < ids.size(); ++i) {
    filters[i] = {ids[i] | CAN_EFF_FLAG, CAN_EFF_MASK | CAN_EFF_FLAG | CAN_RTR_FLAG};
  }
  sockaddr_can addr{};
  addr.can_family = AF_CAN;
  addr.can_ifindex = static_cast<int>(index);
  if (setsockopt(fd, SOL_CAN_RAW, CAN_RAW_FILTER, filters.data(), (keyboard ? ids.size() : 3) * sizeof(can_filter)) < 0 ||
      bind(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) < 0) {
    std::perror("CAN feedback setup"); return 2;
  }
  std::array<unsigned int, 3> counts{};
  Feedback feedback;
  const auto start = Clock::now();
  auto elapsed = [&]() {return std::chrono::duration<double>(Clock::now()-start).count();};
  pollfd pfd{fd, POLLIN, 0};
  while (elapsed() < duration) {
    int ready = poll(&pfd, 1, 20);
    if (ready < 0 && errno == EINTR) { continue; }
    if (ready < 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
      std::cerr << "CAN interface failed during observation\n"; return 2;
    }
    if (!(pfd.revents & POLLIN)) { continue; }
    can_frame raw{};
    iovec buffer{&raw, sizeof(raw)};
    msghdr msg{};
    msg.msg_iov = &buffer;
    msg.msg_iovlen = 1;
    const auto n = recvmsg(fd, &msg, 0);
    if (n < 0 && (errno == EINTR || errno == EAGAIN)) { continue; }
    if (n < 0) { std::perror("CAN receive"); return 2; }
    // SocketCAN marks locally generated frames MSG_DONTROUTE; they are not C8 evidence.
    if (n != sizeof(raw) || raw.can_dlc != 8 ||
        (raw.can_id & (CAN_EFF_FLAG | CAN_RTR_FLAG | CAN_ERR_FLAG)) != CAN_EFF_FLAG) { continue; }
    Frame frame{raw.can_id & CAN_EFF_MASK, {}};
    const auto id = std::find(ids.begin(), ids.end(), frame.id);
    if (id == ids.end()) { continue; }
    if (id-ids.begin() >= 3) {
      std::cerr << "Keyboard admission refused: an existing CAN travel/steering command source is active\n";
      return 3;
    }
    if (msg.msg_flags & MSG_DONTROUTE) { continue; }  // external C8 feedback only
    ++counts[id-ids.begin()];
    std::copy_n(raw.data, 8, frame.data.begin());
    feedback.accept(frame, elapsed());
  }
  close(fd);
  const bool fresh = feedback.fresh(elapsed(), timeout);
  std::cout << argv[1] << " RX 18FF0064=" << counts[0] << " 18FF0164=" << counts[1]
            << " 18FF0364=" << counts[2] << " heartbeat_changed=" << std::boolalpha
            << feedback.heartbeat_progressed << " feedback_fresh=" << fresh << '\n';
  if (fresh) {
    std::cout << "rpm=" << feedback.drive_rpm << " automatic=" << feedback.automatic
              << " estop=" << feedback.estop << " fault=" << unsigned(feedback.fault)
              << " healthy=" << feedback.healthy() << '\n';
    if (feedback.remote_flags) {
      std::cout << "remote_flags=0x" << std::hex << unsigned(feedback.remote_flags) << std::dec
                << " selected=" << feedback.remote_selected() << " stop_latched=" << feedback.stop_latched() << '\n';
    }
    if (feedback.remote_selected() || feedback.stop_latched()) {
      // chaofei_58 keeps automatic (and its latch) until a neutral 00 frame; a timeout never releases it.
      std::cerr << "C8 is still automatic from an earlier session; release it to the lever with the travel "
                   "lever centred: cansend " << argv[1] << " 18FF0360#0000000000000000\n";
    }
  }
  if (keyboard && (!fresh || !feedback.healthy() || feedback.automatic || feedback.drive_rpm != 0 ||
                   feedback.run_state != 0)) {
    std::cerr << "Keyboard admission requires fresh healthy manual-mode feedback and stationary tracks\n";
    return 3;
  }
  return fresh ? 0 : 1;
}

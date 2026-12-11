#pragma once

#include <cstdint>
#include <cstring>
#include <ctime>
#include <limits>
#include <optional>
#include <sys/socket.h>

namespace pkg_can_transceiver_cpp
{

// SO_TIMESTAMPNS reports the kernel receive time in CLOCK_REALTIME.
// Do not substitute callback time when ancillary data is missing.
inline std::optional<timespec> kernel_receive_timestamp(const msghdr & packet)
{
  if ((packet.msg_flags & MSG_CTRUNC) != 0 || packet.msg_control == nullptr) {
    return std::nullopt;
  }
  msghdr view = packet;
  for (auto * control = CMSG_FIRSTHDR(&view); control != nullptr;
    control = CMSG_NXTHDR(&view, control))
  {
    const auto offset = reinterpret_cast<const char *>(control) -
      static_cast<const char *>(view.msg_control);
    if (control->cmsg_len < CMSG_LEN(0) ||
      control->cmsg_len > view.msg_controllen - static_cast<std::size_t>(offset))
    {
      return std::nullopt;
    }
    if (control->cmsg_level != SOL_SOCKET || control->cmsg_type != SCM_TIMESTAMPNS) {
      continue;
    }
    if (control->cmsg_len < CMSG_LEN(sizeof(timespec))) {
      return std::nullopt;
    }
    timespec stamp{};
    std::memcpy(&stamp, CMSG_DATA(control), sizeof(stamp));
    if (stamp.tv_sec < 0 || stamp.tv_sec > std::numeric_limits<int32_t>::max() ||
      stamp.tv_nsec < 0 || stamp.tv_nsec >= 1000000000L)
    {
      return std::nullopt;
    }
    return stamp;
  }
  return std::nullopt;
}

}  // namespace pkg_can_transceiver_cpp

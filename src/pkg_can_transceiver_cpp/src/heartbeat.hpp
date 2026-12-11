#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <linux/can.h>
#include <sys/socket.h>

namespace pkg_can_transceiver_cpp
{

inline bool is_counted_rx_frame(const can_frame & frame, int message_flags)
{
  return (frame.can_id & CAN_EFF_FLAG) != 0U &&
         (frame.can_id & (CAN_RTR_FLAG | CAN_ERR_FLAG)) == 0U &&
         frame.can_dlc <= CAN_MAX_DLEN &&
         (message_flags & MSG_CONFIRM) == 0;
}

inline can_frame make_heartbeat_frame(canid_t id, uint64_t received_count)
{
  if (id > CAN_EFF_MASK) {
    throw std::invalid_argument("Heartbeat CAN ID must be a 29-bit ID without flag bits");
  }
  can_frame frame{};
  frame.can_id = id | CAN_EFF_FLAG;
  frame.can_dlc = CAN_MAX_DLEN;
  for (std::size_t i = 0; i < CAN_MAX_DLEN; ++i) {
    frame.data[i] = static_cast<uint8_t>(received_count >> (8U * i));
  }
  return frame;
}

}  // namespace pkg_can_transceiver_cpp

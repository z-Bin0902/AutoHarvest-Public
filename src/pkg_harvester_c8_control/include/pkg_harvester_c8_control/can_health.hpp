#pragma once

#include <cerrno>
#include <cstdint>
#include <string>
#include <linux/can.h>
#include <linux/can/error.h>

namespace autohar_c8
{
// Transport faults stay latched. Only an explicit, guarded operator reset may clear
// BUS-OFF after reception recovers; fresh feedback/restart alone never allows takeover.
struct CanHealth
{
  std::string fault;
  bool tx_blocked{false};
  uint64_t errors{0}, bus_off_events{0}, tx_attempts{0}, tx_enqueued{0}, tx_failures{0};
  uint32_t last_error_mask{0}, last_failed_id{0}, socket_drops{0};
  uint8_t controller{0}, protocol{0}, location{0};
  int last_tx_errno{0}, last_rx_errno{0}, last_mode_enqueued{-1};

  void fail(const std::string & reason, bool block_tx = false)
  {
    if (fault.empty() || reason == "CAN_bus_off") {fault = reason;}
    tx_blocked = tx_blocked || block_tx;
  }
  void observe_error(const can_frame & frame)
  {
    if (!(frame.can_id & CAN_ERR_FLAG) || frame.can_dlc != CAN_ERR_DLC) {return;}
    ++errors;
    last_error_mask = frame.can_id & CAN_ERR_MASK;
    controller = frame.data[1]; protocol = frame.data[2]; location = frame.data[3];
    if (last_error_mask & CAN_ERR_BUSOFF) {++bus_off_events; fail("CAN_bus_off", true);}
    if (last_error_mask & CAN_ERR_RESTARTED) {fail("CAN_restarted_requires_reconfigure", true);}
    if (last_error_mask & CAN_ERR_TX_TIMEOUT) {fail("CAN_tx_timeout");}
    if ((last_error_mask & CAN_ERR_CRTL) &&
      (controller & (CAN_ERR_CRTL_RX_PASSIVE | CAN_ERR_CRTL_TX_PASSIVE)))
    {fail("CAN_error_passive");}
    if ((last_error_mask & CAN_ERR_CRTL) &&
      (controller & (CAN_ERR_CRTL_RX_OVERFLOW | CAN_ERR_CRTL_TX_OVERFLOW)))
    {fail("CAN_controller_overflow");}
  }
  void record_write(uint32_t id, bool complete, int error)
  {
    ++tx_attempts;
    if (complete) {++tx_enqueued; return;}
    ++tx_failures; last_failed_id = id; last_tx_errno = error;
    fail("CAN_transmit_failed", error == ENETDOWN || error == ENODEV || error == ENXIO || error == EBADF);
  }
};
}  // namespace autohar_c8
